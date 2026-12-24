"""The scored run: how much sooner an engine answers the same questions than a fixed reference, provided it still
answers them as well.

    sharar-eval infer-bench run --url URL --preset core --split hidden --engine hibana --out runs/ib/ref
    sharar-eval infer-bench anchor runs/ib/ref             # once per model: the reference every later run is scored against
    sharar-eval infer-bench run --url URL --preset core --split hidden --engine hibana --out runs/ib/x
    sharar-eval infer-bench score runs/ib/x                # writes runs/ib/x/score.json

`--preset core` sends the five tasks of evals/workloads/core_v1.json. Each request is timed and graded, so there is no
accuracy run an engine could answer with more care than the timed one.

Speed: per task, the seconds the reference spent on the items over the seconds the run spent on the same items, from
sending each request to its last byte as the client's clock reads them; the score is the geometric mean over the tasks,
with a 95% interval. No token count enters it: an engine that reports more tokens gains nothing, and one whose answers
run longer pays for them.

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

What this cannot see: an engine that recognises the public datasets behind the tasks and carries their answers. The
hidden split hides which items count, not that they exist. Read an improving agent's diff.
"""
from __future__ import annotations

import hashlib
import json
import math
from pathlib import Path

from evals.infer_bench import grade, length
from evals.infer_bench import spec as specs

VERSION = "infer-bench-score-v1"
MARGIN = 2.0  # points of accuracy a run may lose against the reference, in all, however many changes it took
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


def set_anchor(run: Path, store: Path) -> Path:
    """Make a finished core run the reference of its spec and model; there is one, and it is not replaced."""
    meta = meta_of(run)
    if bad := problems(run, meta):
        raise SystemExit("infer-bench: not a reference: " + "; ".join(bad))
    path = anchor_path(store, meta)
    if path.exists():
        raise SystemExit(f"infer-bench: {path} already names the reference {json.loads(path.read_text())['run']}; "
                         "another one makes every earlier score incomparable, so remove the file by hand to replace it")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps({"run": str(run.resolve()), "sha256": fingerprint(run), "model": meta["model"],
                                "spec_hash": meta["spec_hash"], "settings": settings(meta.get("server"))}, indent=1) + "\n")
    return path


def anchor(store: Path, meta: dict) -> Path:
    path = anchor_path(store, meta)
    if not path.is_file():
        raise SystemExit(f"infer-bench: no reference for this spec and model ({path}): `infer-bench anchor RUN` sets it")
    a = json.loads(path.read_text())
    run = Path(a["run"])
    if not (run / "run.json").is_file() or fingerprint(run) != a["sha256"]:
        raise SystemExit(f"infer-bench: the reference {run} is gone or its logs changed since it was set")
    return run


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


def task(ref: Path, run: Path) -> dict:
    """One cell of both runs: seconds and answers over the items they share."""
    from evals import suite
    a, b = grade.log(ref), grade.log(run)
    if grade.same_prompts(a, b) is not True:
        return {"cell": run.name, "error": "its prompts are not the reference's"}
    marks = [{k: right(s) for k, (_, s) in grade.once(grade.grade_cell(d, write=False)).items()} for d in (ref, run)]
    seconds = [{r["index"]: r["done"] - r["sent"] for r in rs} for rs in (a, b)]
    keys = sorted(set(marks[0]) & set(marks[1]))
    ta, tb = ([s[k] for k in keys] for s in seconds)
    pairs = [(marks[0][k], marks[1][k]) for k in keys]
    return {"cell": run.name, "n": len(keys), "seconds": [round(sum(ta), 1), round(sum(tb), 1)],
            "speedup": length.ratio(tb, ta), "accuracy": suite.paired_acc(*map(list, zip(*pairs))), "pairs": pairs,
            "length": length.paired(a, b)}


def judge(tasks: list[dict]) -> tuple[str, dict, list[str]]:
    """The accuracy verdict over the tasks, the pooled difference, and the reasons."""
    from evals import suite
    pooled = suite.paired_acc(*map(list, zip(*[p for t in tasks for p in t["pairs"]])))
    worse = [f"{t['cell']} {q['delta']:+.1f} points (p {q['p']:.2g})" for t in tasks
             if (q := t["accuracy"])["p"] < TASK_P / len(tasks) and q["losses"] > q["wins"]]
    lo, hi = pooled["ci95"]
    said = f"{pooled['delta']:+.2f} points [{lo:+.2f}, {hi:+.2f}] over {pooled['n']} answers"
    if pooled["p"] < 0.05 and pooled["losses"] > pooled["wins"] or pooled["delta"] < -MARGIN:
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
    ref = anchor(store, meta)
    base = meta_of(ref)
    tasks = [task(ref / "cells" / d.name, d) for d in sorted((run / "cells").iterdir())]
    if bad := [f"{t['cell']}: {t['error']}" for t in tasks if "error" in t]:
        return {**out, "verdict": "refused", "reasons": bad}
    verdict, pooled, reasons = judge(tasks)
    speed = length.pooled([t["speedup"] for t in tasks])
    for t in tasks:
        del t["pairs"]
    return {**out, "verdict": verdict, "reasons": reasons, "score": round(speed["ratio"], 4) if verdict == "holds" else None,
            "speedup": {"ratio": round(speed["ratio"], 4), "ci95": [round(x, 4) for x in speed["ci95"]]},
            "accuracy": pooled, "reference": str(ref), "settings": differences(base.get("server"), meta.get("server")),
            "tasks": tasks}


def render(s: dict) -> str:
    lines = [f"{s['run']}: {s['model']}, {s['split']} split"]
    for t in s.get("tasks", []):
        q, x = t["accuracy"], t["length"]
        lines.append(f"  {t['cell']:<32} n={t['n']:<4} {t['seconds'][0]:>7.0f} -> {t['seconds'][1]:<7.0f} s  "
                     f"{length.text(t['speedup'])}  right {100 * q['base']:.1f} -> {100 * q['cand']:.1f}"
                     + (f"  tokens x{x['ratio']:.2f}" if x else ""))
    if s["speedup"]:
        lines.append(f"  answers {length.text(s['speedup'])} as fast as {s['reference']}")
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
    print(f"reference set: {set_anchor(Path(args.run), store_of(args))}")
    return 0


def score_cmd(args) -> int:
    s = score(Path(args.run), store_of(args))
    (Path(args.run) / "score.json").write_text(json.dumps(s, indent=1) + "\n")
    print(render(s))
    return 0


def add_parser(sub) -> None:
    for name, fn, about in (("score", score_cmd, "a core run against the reference: one number, or why there is none"),
                            ("anchor", anchor_cmd, "make a core run the fixed reference of its spec and model")):
        p = sub.add_parser(name, help=about)
        p.add_argument("run")
        p.add_argument("--baselines", help="the store (default: $HIBANA_RESULTS/infer-bench/baselines)")
        p.set_defaults(fn=fn)
