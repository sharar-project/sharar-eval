"""The scored run: how much sooner an engine answers the same questions than a fixed reference, provided it still
answers them as well.

    sharar-eval infer-bench run --url URL --preset core --split hidden --engine hibana --out runs/ib/ref1   # and ref2
    sharar-eval infer-bench anchor runs/ib/ref1 runs/ib/ref2   # once per model: what every later run is scored against
    sharar-eval infer-bench run --url URL --preset core --split hidden --engine hibana --out runs/ib/x
    sharar-eval infer-bench score runs/ib/x                # writes runs/ib/x/score.json
    sharar-eval infer-bench frontier runs/ib/*             # which settings nothing else beats

`--preset core` sends the five tasks of evals/workloads/core_v1.json. Each request is timed and graded, so there is no
accuracy run an engine could answer with more care than the timed one.

Speed: per question, the seconds the reference took over the seconds the run took, from sending the request to its last
byte as the client's clock reads them; a task is the geometric mean over its questions and the score that over the
tasks, with a 95% interval. A ratio of total seconds would hang on the few longest answers. No token count enters it: an engine that reports more tokens gains nothing, and one whose answers
run longer pays for them.

The reference is one exact run or several: an item's reference time and mark are their means. Sampled reasoning differs as
much between two exact runs as between exact and a lossy one, and the reference's half of that noise is paid for once.

Accuracy: the same items paired, right or wrong (RULER: right at 100), over all tasks. It
  holds    when the 95% interval of the difference stays above -MARGIN points and no task is significantly worse
  worse    when a task or the whole is significantly worse, or the difference itself is below -MARGIN
  unclear  otherwise: the run is too small to tell. It is not a pass.
Only a run whose accuracy holds has a score; `speedup` is there for the others, named apart so it is not mistaken for one.

A run is refused, not scored, when a request failed, a cell is missing or invalid (the degeneration guard), its prompts
or items differ from the reference's, or the engine's settings changed while it ran. The reference is the one `anchor`
stored, with the sha256 of its logs: a run cannot choose an easier one, nor the last accepted change, against which
small losses would add up unseen. The settings the two servers reported about themselves are compared and every
difference is listed, whatever --engine-version says.

Memory: what the two engines say they hold beside their KV and state pools is printed, not scored: a second copy of the
weights is speed bought with room for conversations, and only the engine can say how much. `frontier` weighs the three
against each other: of the runs whose accuracy holds, it keeps each that no other beats. One beats another when it is no
worse in speed, accuracy or memory as measured and, on the answers both gave, faster or more accurate beyond the noise, or
smaller by more than MEMORY.

What this cannot see: an engine that recognises the public datasets behind the tasks and carries their answers. The
hidden split hides which items count, not that they exist. Read an improving agent's diff.
"""
from __future__ import annotations

import hashlib
import json
import math
from pathlib import Path

from evals.infer_bench import grade, length, metrics
from evals.infer_bench import spec as specs

VERSION = "infer-bench-score-v2"
MARGIN = 2.0  # points of accuracy a run may lose against the reference, in all, however many changes it took
MEMORY = 1.0  # GiB under which two engines hold the same: launches of one configuration differ by some tenths
TASK_P = 0.05  # over the tasks together (Bonferroni), so a harmless run is not rejected for having five of them


def settings(info: dict | None) -> dict:
    """What a server says about how it is set up, flat, without its counters: the parts two launches share."""
    out = {}

    def walk(prefix: str, value) -> None:
        if isinstance(value, dict):
            for k, v in value.items():
                walk(f"{prefix}.{k}" if prefix else k, v)
        else:
            out[prefix] = value
    info = info or {}
    walk("", {k: info[k] for k in ("engine", "version", "target", "model_path", "revision", "context_length",
                                   "max_running_requests", "speculative", "kv_cache_dtype", "config") if k in info})
    return out


def differences(a: dict | None, b: dict | None) -> dict[str, list]:
    x, y = settings(a), settings(b)
    return {k: [x.get(k), y.get(k)] for k in sorted({*x, *y}) if x.get(k) != y.get(k)}


def held(info: dict | None) -> float | None:
    """GiB an engine reports holding beside its KV and state pools, which take whatever is left."""
    ledger = (info or {}).get("ledger_gib")
    return round(sum(v for k, v in ledger.items() if k not in ("kv_pool", "state_pool")), 1) if ledger else None


def fingerprint(run: Path) -> str:
    h = hashlib.sha256()
    for path in [run / "run.json", *sorted((run / "cells").glob("*/requests.jsonl"))]:
        h.update(path.parent.name.encode() + b"\0" + hashlib.sha256(path.read_bytes()).digest())
    return h.hexdigest()


def anchor_path(store: Path, meta: dict) -> Path:
    model = hashlib.sha256(meta["model"].encode()).hexdigest()[:12]
    return Path(store) / "anchors" / f"{meta['spec_hash'].removeprefix('sha256:')}-{model}.json"


def meta_of(run: Path) -> dict:
    if not (run / "run.json").is_file():
        raise SystemExit(f"infer-bench: {run} is not a run directory (no run.json)")
    return json.loads((run / "run.json").read_text())


def set_anchor(runs: list[Path], store: Path) -> Path:
    """Make finished core runs of one configuration the reference of their spec and model; it is not replaced."""
    metas = [meta_of(run) for run in runs]
    meta = metas[0]
    prints = [fingerprint(run) for run in runs]
    for run, m in zip(runs, metas):
        if bad := problems(run, m):
            raise SystemExit(f"infer-bench: {run} is not a reference: " + "; ".join(bad))
        if other := [k for k in ("spec_hash", "model") if m[k] != meta[k]] + list(differences(meta.get("server"), m.get("server"))):
            raise SystemExit(f"infer-bench: {runs[0]} and {run} are not one configuration: {', '.join(other)}")
    if len(set(prints)) < len(prints):
        raise SystemExit("infer-bench: the same run is given twice")
    path = anchor_path(store, meta)
    if path.exists():
        raise SystemExit(f"infer-bench: {path} already names the reference {json.loads(path.read_text())['runs']}; "
                         "another one makes every earlier score incomparable, so remove the file by hand to replace it")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps({"runs": [str(run.resolve()) for run in runs], "sha256": prints, "model": meta["model"],
                                "spec_hash": meta["spec_hash"], "settings": settings(meta.get("server"))}, indent=1) + "\n")
    return path


def anchor(store: Path, meta: dict) -> list[Path]:
    path = anchor_path(store, meta)
    if not path.is_file():
        raise SystemExit(f"infer-bench: no reference for this spec and model ({path}): `infer-bench anchor RUN...` sets it")
    a = json.loads(path.read_text())
    runs = [Path(run) for run in a["runs"]]
    for run, sha256 in zip(runs, a["sha256"]):
        if not (run / "run.json").is_file() or fingerprint(run) != sha256:
            raise SystemExit(f"infer-bench: the reference {run} is gone or its logs changed since it was set")
    return runs


def problems(run: Path, meta: dict) -> list[str]:
    """Why a run cannot be scored at all."""
    from evals.infer_bench.run import cell_name, load_cells
    out, cells = [], load_cells(run)
    if meta["spec"].get("cells") != list(specs.PRESETS["core"]["cells"]):
        return ["not a run of --preset core"]
    for name in (cell_name(*c.split()) for c in specs.PRESETS["core"]["cells"]):
        if name not in cells:
            out.append(f"{name}: not run")
            continue
        out += [f"{name}: {r}" for r in cells[name].get("invalid") or [] if "steady-state" not in r]
        if failed := sum(bool(r.get("error")) for r in grade.log(run / "cells" / name)):
            out.append(f"{name}: {failed} requests failed")
    if changed := differences(meta.get("server"), meta.get("server_after", meta.get("server"))):
        out.append(f"the engine's settings changed during the run: {', '.join(changed)}")
    return list(dict.fromkeys(out))


def right(score) -> bool:
    return score if isinstance(score, bool) else score >= 100.0


def paired(marks: list[tuple[list[bool], bool]]) -> dict:
    """(each reference run's mark, the candidate's) per item: the difference to the references' mean in points, with its 95%
    interval over the items. p is McNemar's against each reference alone, the largest: exact runs can repeat each other to
    the letter, and a copy is no second witness."""
    from evals import suite
    n, cand = len(marks), [c for _, c in marks]
    base = [sum(r) / len(r) for r, _ in marks]
    diffs = [c - b for b, c in zip(base, cand)]
    d = sum(diffs) / n
    half = 1.96 * math.sqrt(sum((x - d) ** 2 for x in diffs)) / n
    return {"n": n, "base": sum(base) / n, "cand": sum(cand) / n, "delta": 100 * d, "ci95": [100 * (d - half), 100 * (d + half)],
            "wins": sum(x > 0 for x in diffs), "losses": sum(x < 0 for x in diffs),
            "p": max(suite.mcnemar(list(one), cand)["p"] for one in zip(*(r for r, _ in marks)))}


def task(refs: list[Path], run: Path) -> dict:
    """One cell of the run and the reference runs: seconds, tokens and answers over the items they share."""
    logs = [grade.log(d) for d in (*refs, run)]
    if any(grade.same_prompts(log, logs[-1]) is not True for log in logs[:-1]):
        return {"cell": run.name, "error": "its prompts are not the reference's"}
    marks = [{i: right(s) for i, (_, s) in grade.once(grade.grade_cell(d, write=False)).items()} for d in (*refs, run)]
    keys, k = sorted(set.intersection(*map(set, marks))), len(refs)

    def both(value) -> tuple[list[float], list[float]]:
        per = [{r["index"]: value(r) for r in log} for log in logs]
        return [sum(p[i] for p in per[:k]) / k for i in keys], [per[k][i] for i in keys]
    ta, tb = both(lambda r: r["done"] - r["sent"])
    wrote = both(lambda r: metrics.tokens(r) or 0)
    pairs = [([m[i] for m in marks[:k]], marks[k][i]) for i in keys]
    return {"cell": run.name, "n": len(keys), "seconds": [round(sum(ta), 1), round(sum(tb), 1)],
            "speedup": length.typical(tb, ta), "accuracy": paired(pairs), "pairs": pairs,
            "length": length.ratio(*wrote) if all(map(sum, wrote)) else None}


def judge(tasks: list[dict]) -> tuple[str, dict, list[str]]:
    """The accuracy verdict over the tasks, the pooled difference, and the reasons."""
    pooled = paired([p for t in tasks for p in t["pairs"]])
    worse = [f"{t['cell']} {q['delta']:+.1f} points (p {q['p']:.2g})" for t in tasks
             if (q := t["accuracy"])["p"] < TASK_P / len(tasks) and q["delta"] < 0]
    lo, hi = pooled["ci95"]
    said = f"{pooled['delta']:+.2f} points [{lo:+.2f}, {hi:+.2f}] over {pooled['n']} answers"
    if pooled["p"] < 0.05 and pooled["delta"] < 0 or pooled["delta"] < -MARGIN:
        worse.append(said)
    if worse:
        return "worse", pooled, worse
    if lo < -MARGIN:
        return "unclear", pooled, [f"{said}: a loss of more than {MARGIN:g} is not ruled out"]
    return "holds", pooled, [said]


def score(run: Path, store: Path) -> dict:
    meta = meta_of(run)
    out = {"version": VERSION, "run": str(run), "model": meta["model"], "split": meta["spec"].get("split", "public"),
           "score": None, "speedup": None, "accuracy": None}
    if bad := problems(run, meta):
        return {**out, "verdict": "refused", "reasons": bad}
    refs = anchor(store, meta)
    base = meta_of(refs[0])
    tasks = [task([ref / "cells" / d.name for ref in refs], d) for d in sorted((run / "cells").iterdir())]
    if bad := [f"{t['cell']}: {t['error']}" for t in tasks if "error" in t]:
        return {**out, "verdict": "refused", "reasons": bad}
    verdict, pooled, reasons = judge(tasks)
    speed = length.pooled([t["speedup"] for t in tasks])
    for t in tasks:
        del t["pairs"]
    return {**out, "verdict": verdict, "reasons": reasons, "score": round(speed["ratio"], 4) if verdict == "holds" else None,
            "speedup": {"ratio": round(speed["ratio"], 4), "ci95": [round(x, 4) for x in speed["ci95"]]},
            "accuracy": pooled, "reference": [str(ref) for ref in refs], "settings": differences(base.get("server"), meta.get("server")),
            "memory_gib": [held(base.get("server")), held(meta.get("server"))],
            "tasks": tasks}


def beats(a: dict, b: dict) -> list[str]:
    """What the scored run `a` does better than `b`, when it does nothing worse; else nothing."""
    size = [s["memory_gib"][1] for s in (a, b)]
    if a["speedup"]["ratio"] < b["speedup"]["ratio"] or a["accuracy"]["delta"] < b["accuracy"]["delta"]:
        return []
    if None in size or size[0] - size[1] > MEMORY:
        return []
    tasks = [task([Path(b["run"]) / "cells" / d.name], d) for d in sorted((Path(a["run"]) / "cells").iterdir())]
    if any("error" in t for t in tasks):
        return []
    speed, right = length.pooled([t["speedup"] for t in tasks]), paired([p for t in tasks for p in t["pairs"]])
    return ([f"faster, {length.text(speed)}"] if speed["ci95"][0] > 1 else []) + (
        [f"more accurate, {right['delta']:+.2f} points"] if right["ci95"][0] > 0 and right["p"] < 0.05 else []) + (
        [f"{size[1] - size[0]:.1f} GiB smaller"] if size[1] - size[0] > MEMORY else [])


def frontier(scores: list[dict]) -> list[dict]:
    """The scores, fastest first, each with why it is off the frontier (`off`), or None for the ones on it."""
    held = [s for s in scores if s["verdict"] == "holds"]
    out = []
    for s in scores:
        off = None if s in held else f"accuracy {s['verdict']}" if s["verdict"] != "refused" else "refused: " + "; ".join(s["reasons"])
        for other in held if off is None else []:
            if other is not s and (why := beats(other, s)):
                off = f"beaten by {Path(other['run']).name}: {', '.join(why)}"
                break
        out.append({**s, "off": off})
    return sorted(out, key=lambda s: -(s["speedup"] or {"ratio": 0})["ratio"])


def render_frontier(rows: list[dict]) -> str:
    lines = [f"  {'run':<24} {'as fast as the reference':<24} {'accuracy, points':<22} {'GiB':>5}"]
    for s in rows:
        line = f"{' ' if s['off'] else '*'} {Path(s['run']).name:<24} "
        if q := s["accuracy"]:
            size = s["memory_gib"][1]
            points = f"{q['delta']:+.2f} [{q['ci95'][0]:+.2f}, {q['ci95'][1]:+.2f}]"
            line += f"{length.text(s['speedup']):<24} {points:<22} {'?' if size is None else format(size, '.1f'):>5}  "
        lines.append((line + (s["off"] or "")).rstrip())
    return "\n".join([*lines, "* on the frontier: nothing here is as fast, as accurate and as small, and clearly better in one of them"])


def render(s: dict) -> str:
    lines = [f"{s['run']}: {s['model']}, {s['split']} split"]
    for t in s.get("tasks", []):
        q, x = t["accuracy"], t["length"]
        lines.append(f"  {t['cell']:<32} n={t['n']:<4} {t['seconds'][0]:>7.0f} -> {t['seconds'][1]:<7.0f} s  "
                     f"{length.text(t['speedup'])}  right {100 * q['base']:.1f} -> {100 * q['cand']:.1f}"
                     + (f"  tokens x{x['ratio']:.2f}" if x else ""))
    if s["speedup"]:
        lines.append(f"  answers {length.text(s['speedup'])} as fast as {', '.join(s['reference'])}")
    if None not in (memory := s.get("memory_gib") or [None]):
        lines.append(f"  memory beside the KV pool {memory[0]:.1f} -> {memory[1]:.1f} GiB, by the engine's own account (not scored)")
    lines += [f"  {k}: {a!r} -> {b!r}" for k, (a, b) in s.get("settings", {}).items()]
    lines.append(f"accuracy {s['verdict']}: " + "; ".join(s["reasons"]) if s["verdict"] != "refused"
                 else "refused: " + "; ".join(s["reasons"]))
    lines.append(f"score: {s['score'] if s['score'] is not None else 'none'}")
    if s["split"] != "hidden":
        lines.append("(public split: a development figure)")
    return "\n".join(lines)


def store_of(args) -> Path:
    from evals.infer_bench import baselines
    return Path(args.baselines) if args.baselines else baselines.default_store()


def anchor_cmd(args) -> int:
    print(f"reference set: {set_anchor([Path(run) for run in args.run], store_of(args))}")
    return 0


def score_cmd(args) -> int:
    s = score(Path(args.run), store_of(args))
    (Path(args.run) / "score.json").write_text(json.dumps(s, indent=1) + "\n")
    print(render(s))
    return 0


def frontier_cmd(args) -> int:
    print(render_frontier(frontier([score(Path(run), store_of(args)) for run in args.run])))
    return 0


def add_parser(sub) -> None:
    for name, fn, about in (("score", score_cmd, "a core run against the reference: one number, or why there is none"),
                            ("anchor", anchor_cmd, "make core runs of `exact` the fixed reference of their spec and model"),
                            ("frontier", frontier_cmd, "core runs by speed, accuracy and memory: the ones no other beats")):
        p = sub.add_parser(name, help=about)
        p.add_argument("run", **({} if name == "score" else {"nargs": "+"}))
        p.add_argument("--baselines", help="the store (default: $HIBANA_RESULTS/infer-bench/baselines)")
        p.set_defaults(fn=fn)
