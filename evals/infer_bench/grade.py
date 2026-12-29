"""Grading from the log, after the run, and the paired comparison of two runs.

`infer-bench grade RUN` scores every logged request that carries grading data (the graded corpora, ruler, mrcr and
longproc) with the scorers `sharar-eval run`, `accuracy`, `hard` and `tts` use (MRCR's and LongProc's own rules:
longctx.py), on the reply only (thinking is not graded: text before a
`</think>` left in the reply is dropped, and a reply capped inside its thinking scores as wrong, as hard_eval grades),
and writes grades.json per cell. A failed or empty request scores as wrong. Grading needs no server, so code is
executed after the engine has been timed, not while. Kinds: right/wrong (number, humaneval, mbpp, choice, ifeval,
ifbench, math, toolcall) and 0-100 scores (ruler2, chrf, mrcr, longproc).

`infer-bench compare BASE CAND` pairs two runs of the same spec cell by cell: speed ratios and tau from the cells, and
for graded cells the paired quality difference request by request (the same index is the same item in two runs of one
spec; an index whose items differ is left out, and an item sent twice counts once): McNemar and a normal interval for right/wrong tasks, a paired bootstrap for 0-100 scores (RULER, chrF++, MRCR,
LongProc). The verdict
follows Hibana's lossy gate: worse when a cell is significantly worse (p < 0.05, more losses than wins) or the pooled
right/wrong difference is below -2.0 points. Power: the 95% interval of a paired right/wrong comparison of n items is
about +-1.96 x sqrt(d / n), d the share of items whose answer changed, so a loss is detected (p < 0.05) 80% of the time
from about 2.8 x sqrt(d / n); a level states that at d = 5% over its pool before a run (`infer-bench list`), `compare`
at the d it observed.
"""
from __future__ import annotations

import json
import math
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

BINARY = ("number", "humaneval", "mbpp", "choice", "ifeval", "ifbench", "math", "toolcall")
SCORED = ("ruler", "ruler-basic", "wmt")  # graded corpora scored 0-100, outside the pooled right/wrong
CODE = ("humaneval", "mbpp")
POOLED_FLOOR = -2.0  # points
DISCORDANT = 0.05  # the share of changed answers a level's power is stated at before a run
POWER_Z = 1.96 + 0.84  # two-sided 5% test, 80% power


def score(grade: dict, text: str, rec: dict | None = None):
    """True/False for right/wrong tasks, 0-100 for RULER, chrF++, MRCR and LongProc. `rec` is the logged request (toolcall's calls)."""
    from evals import accuracy_eval as acc
    kind = grade["kind"]
    if kind == "number":
        return acc.same_number(acc.gsm_pred(text), grade["gold"])
    if kind == "humaneval":
        return acc.he_check(acc.he_program(grade["prompt"], text, grade["entry_point"]), grade["test"], grade["entry_point"])[0]
    if kind == "mbpp":
        blocks = acc.BLOCK.findall(text)
        return acc.he_check(grade["setup"] + "\n" + (max(blocks, key=len) if blocks else text), grade["test"], None)[0]
    if kind == "ruler2":
        from evals import ruler2
        return ruler2.score(grade["match"], text, grade["expected"])
    if kind == "choice":
        from evals import hard_eval
        return hard_eval.choice_pred(text) == grade["gold"]
    if kind in ("ifeval", "ifbench"):
        import langdetect

        from evals import hard_eval
        langdetect.DetectorFactory.seed = 0  # unseeded, one reply's language check flips between two gradings
        return hard_eval.ifeval_grade(grade, text, kind)["correct"]
    if kind == "chrf":
        import sacrebleu
        return sacrebleu.sentence_chrf(text.strip(), [grade["target"]], word_order=2).score
    if kind == "math":
        from evals.infer_bench import graded
        return graded.math_right(text, grade["gold"])
    if kind == "toolcall":
        from evals.infer_bench import graded
        return graded.toolcall_right(grade, rec or {})
    if kind in ("mrcr", "longproc"):
        from evals.infer_bench import longctx
        if kind == "mrcr":
            return longctx.mrcr_score(text, grade["answer"], grade["prefix"])
        return longctx.longproc_score(grade["task"], text, grade["reference"])
    raise ValueError(f"unknown grade kind {kind!r}")


def reply(rec: dict) -> str:
    """The reply without its thinking, as accuracy_eval.ask takes it: after a `</think>` left in the text, and nothing
    when thinking was on and the request was capped before any reply."""
    text = rec.get("text") or ""
    if "</think>" in text:
        return text.rsplit("</think>", 1)[1].lstrip()
    on = ((rec.get("request") or {}).get("chat_template_kwargs") or {}).get("enable_thinking")
    if on and not rec.get("reasoning") and rec.get("finish") == "length":
        return ""
    return text


def detectable(n: int, d: float = DISCORDANT) -> float | None:
    """The loss in points a paired right/wrong comparison of n items detects 80% of the time: 2.8 x sqrt(d / n)."""
    return round(100 * POWER_Z * math.sqrt(d / n), 2) if n else None


def pool_size(corpus: str, split: str) -> int | None:
    """Items in a short corpus's pool on one side of the split, or None when its data is not here."""
    from evals.infer_bench import corpora, graded, hidden
    try:
        return len(hidden.select(corpora.pool(corpus, "short"), split, hidden.key(), f"{graded.source(corpus)} short"))
    except SystemExit:
        return None


def stated_power(preset: dict) -> dict | None:
    """A level's right/wrong items per corpus, each count capped at its split's pool ("all": the pool), and at d = 5%
    the loss each and the whole level detect (None: not a level). A corpus whose data is not here is left out, and named."""
    from evals.infer_bench import corpora, graded
    counts, missing = {}, []
    for c, n in (preset.get("requests") or {}).items():
        if c in preset["corpus"] and c in corpora.GRADED and c not in (*SCORED, *graded.UNGRADED):
            if (size := pool_size(c, preset.get("split", "public"))) is None:
                missing.append(c)
            else:
                counts[c] = size if n == "all" else min(n, size)
    if not counts and not missing:
        return None
    total = sum(counts.values())
    return {"n": total, "detectable": detectable(total), "by_corpus": {c: detectable(n) for c, n in counts.items()},
            "missing": missing}


def grade_cell(cell: Path, write: bool = True) -> dict | None:
    recs = [json.loads(line) for line in (cell / "requests.jsonl").read_text().splitlines() if line.strip()]
    graded = [r for r in recs if r.get("grade")]
    if not graded:
        return None

    def one(r):
        text = reply(r)
        ok = not r.get("error") and (text or r.get("tool_calls"))
        s = score(r["grade"], text, r) if ok else (False if r["grade"]["kind"] in BINARY else 0.0)
        return {"index": r["index"], "item": r["item"], "group": r["grade"].get("group", ""), "score": s}

    # HumanEval and MBPP run each program in its own process, so threads overlap them; the rest grade in order, as
    # langdetect's lazy profile loading is not thread-safe (IFEval checks failed at random under threads)
    if graded[0]["grade"]["kind"] in CODE:
        with ThreadPoolExecutor(max_workers=8) as pool:
            items = sorted(pool.map(one, graded), key=lambda x: x["index"])
    else:
        items = sorted(map(one, graded), key=lambda x: x["index"])
    binary = graded[0]["grade"]["kind"] in BINARY
    values = [100.0 * x["score"] if binary else x["score"] for x in items]
    groups = sorted({x["group"] for x in items if x["group"]})
    out = {"kind": "binary" if binary else "score", "n": len(items), "mean": round(sum(values) / len(values), 2),
           "by_group": {g: round(sum(v for x, v in zip(items, values) if x["group"] == g) /
                                 sum(1 for x in items if x["group"] == g), 2) for g in groups},
           "items": items}
    if write:
        (cell / "grades.json").write_text(json.dumps(out, indent=1) + "\n")
    return out


def grade_run(run: Path, force: bool = False) -> dict[str, dict]:
    out = {}
    for cell in sorted((run / "cells").iterdir()):
        if (cell / "grades.json").exists() and not force:
            out[cell.name] = json.loads((cell / "grades.json").read_text())
        elif (cell / "requests.jsonl").exists() and (g := grade_cell(cell)):
            out[cell.name] = g
    return out


def once(grades: dict) -> dict[int, tuple[str, object]]:
    """index -> (item, score), each item at its first index only: a cell that cycled its pool counts an item once."""
    out, seen = {}, set()
    for x in sorted(grades["items"], key=lambda x: x["index"]):
        if x["item"] not in seen:
            seen.add(x["item"])
            out[x["index"]] = (x["item"], x["score"])
    return out


def paired(base: dict, cand: dict) -> dict | None:
    """The paired difference over the indices holding the same item in both cells (another item there is not a pair)."""
    from evals import hard_eval, suite
    bi, ci = once(base), once(cand)
    common = sorted(i for i in set(bi) & set(ci) if bi[i][0] == ci[i][0])
    b, c = {i: bi[i][1] for i in common}, {i: ci[i][1] for i in common}
    if not common:
        return None
    if base["kind"] == "binary":
        return {"kind": "binary", **suite.paired_acc([bool(b[i]) for i in common], [bool(c[i]) for i in common]),
                "pairs": [(bool(b[i]), bool(c[i])) for i in common]}
    r = hard_eval.paired_scores([b[i] for i in common], [c[i] for i in common])
    return {"kind": "score", "n": len(common), "base": sum(b[i] for i in common) / len(common),
            "cand": sum(c[i] for i in common) / len(common), **r}


def compare(base_dir: Path, cand_dir: Path) -> dict:
    from evals import suite
    from evals.infer_bench import length
    from evals.infer_bench.run import load_cells
    meta = [json.loads((d / "run.json").read_text()) for d in (base_dir, cand_dir)]
    same_spec = meta[0]["spec_hash"] == meta[1]["spec_hash"]
    cells_b, cells_c = load_cells(base_dir), load_cells(cand_dir)
    grades_b, grades_c = (grade_run(base_dir), grade_run(cand_dir)) if same_spec else ({}, {})
    rows, pairs, worse = [], [], []
    for name in sorted(set(cells_b) & set(cells_c)):
        sb, sc = cells_b[name], cells_c[name]
        row = {"cell": name, "steady_ratio": ratio(sb, sc, "steady_tps"),
               "request_ratio": ratio(sb, sc, "per_request_tps_p50"),
               "tau": [(sb.get("spec") or {}).get("accept_length"), (sc.get("spec") or {}).get("accept_length")],
               "invalid": bool(sb.get("invalid") or sc.get("invalid")),
               "same_prompts": None}
        if same_spec:
            logs = [log(d / "cells" / name) for d in (base_dir, cand_dir)]
            row["same_prompts"], row["length"] = same_prompts(*logs), length.paired(*logs)
        if name in grades_b and name in grades_c and (q := paired(grades_b[name], grades_c[name])):
            pairs += q.pop("pairs", [])
            if q["p"] < 0.05 and q["losses"] > q["wins"]:
                worse.append(f"{name}: {q['delta']:+.2f} points (p={q['p']:.3g})")
            row["quality"] = q
        rows.append(row)
    pooled = suite.paired_acc([a for a, _ in pairs], [b for _, b in pairs]) if pairs else None
    if pooled:
        pooled["discordant"] = (pooled["wins"] + pooled["losses"]) / pooled["n"]
        pooled["detectable"] = detectable(pooled["n"], pooled["discordant"])
    if pooled and pooled["delta"] < POOLED_FLOOR:
        worse.append(f"pooled: {pooled['delta']:+.2f} points, below {POOLED_FLOOR}")
    graded = any("quality" in r for r in rows)
    lengths = [r["length"] for r in rows if r.get("length") and (r.get("quality") or {}).get("kind") == "binary"]
    return {"base": str(base_dir), "cand": str(cand_dir), "same_spec": same_spec, "cells": rows, "pooled": pooled,
            "length": length.pooled(lengths),  # over the right/wrong cells: RULER's few long answers would swamp it
            "worse": worse, "verdict": ("worse" if worse else "not worse") if graded else "not graded"}


def log(cell: Path) -> list[dict]:
    """A cell's logged requests; none for a sessions cell, whose turns replay recorded lengths."""
    path = cell / "requests.jsonl"
    return [json.loads(x) for x in path.read_text().splitlines() if x.strip()] if path.exists() else []


def same_prompts(base: list[dict], cand: list[dict]) -> bool | None:
    """Whether two cells sent the same prompts, tags included (None: a log without them, as a sessions cell's). Prompts
    that differ only in their tag still flip greedy answers, which adds noise to a paired difference."""
    sent = [{r["index"]: r["prompt_sha256"] for r in rows if r.get("prompt_sha256")} for rows in (base, cand)]
    return sent[0] == sent[1] if all(sent) else None


def ratio(a: dict, b: dict, key: str) -> float | None:
    return b[key] / a[key] if a.get(key) and b.get(key) else None
