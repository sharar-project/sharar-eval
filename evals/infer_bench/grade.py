"""Grading from the log, after the run, and the paired comparison of two runs.

`infer-bench grade RUN` scores every logged request that carries grading data (graded corpora: gsm8k, mgsm, humaneval,
ruler, mrcr, longproc) with the scorers `sharar-eval run` uses (MRCR's and LongProc's own rules: longctx.py), on the reply only (thinking is not graded), and writes grades.json per
cell. A failed or empty request scores as wrong. Grading needs no server, so code is executed after the engine has
been timed, not while.

`infer-bench compare BASE CAND` pairs two runs of the same spec cell by cell: speed ratios and tau from the cells, and
for graded cells the paired quality difference request by request (the same index is the same item in two runs of one
spec): McNemar and a normal interval for right/wrong tasks, a paired bootstrap for the 0-100 scores of RULER, MRCR and LongProc. The verdict
follows Hibana's lossy gate: worse when a cell is significantly worse (p < 0.05, more losses than wins) or the pooled
right/wrong difference is below -2.0 points; the pooled interval's half-width is the smallest loss the run can see.
"""
from __future__ import annotations

import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

BINARY = ("number", "humaneval")
POOLED_FLOOR = -2.0  # points


def score(grade: dict, text: str):
    """True/False for right/wrong tasks, 0-100 for RULER, MRCR and LongProc."""
    from evals import accuracy_eval as acc
    kind = grade["kind"]
    if kind == "number":
        return acc.same_number(acc.gsm_pred(text), grade["gold"])
    if kind == "humaneval":
        return acc.he_check(acc.he_program(grade["prompt"], text, grade["entry_point"]), grade["test"], grade["entry_point"])[0]
    if kind == "ruler2":
        from evals import ruler2
        return ruler2.score(grade["match"], text, grade["expected"])
    if kind in ("mrcr", "longproc"):
        from evals.infer_bench import longctx
        if kind == "mrcr":
            return longctx.mrcr_score(text, grade["answer"], grade["prefix"])
        return longctx.longproc_score(grade["task"], text, grade["reference"])
    raise ValueError(f"unknown grade kind {kind!r}")


def grade_cell(cell: Path) -> dict | None:
    recs = [json.loads(line) for line in (cell / "requests.jsonl").read_text().splitlines() if line.strip()]
    graded = [r for r in recs if r.get("grade")]
    if not graded:
        return None

    def one(r):
        ok = not r.get("error") and r.get("text")
        s = score(r["grade"], r["text"]) if ok else (False if r["grade"]["kind"] in BINARY else 0.0)
        return {"index": r["index"], "item": r["item"], "group": r["grade"].get("group", ""), "score": s}

    with ThreadPoolExecutor(max_workers=8) as pool:  # HumanEval runs each program in its own process
        items = sorted(pool.map(one, graded), key=lambda x: x["index"])
    binary = graded[0]["grade"]["kind"] in BINARY
    values = [100.0 * x["score"] if binary else x["score"] for x in items]
    groups = sorted({x["group"] for x in items if x["group"]})
    out = {"kind": "binary" if binary else "score", "n": len(items), "mean": round(sum(values) / len(values), 2),
           "by_group": {g: round(sum(v for x, v in zip(items, values) if x["group"] == g) /
                                 sum(1 for x in items if x["group"] == g), 2) for g in groups},
           "items": items}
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


def paired(base: dict, cand: dict) -> dict:
    from evals import hard_eval, suite
    b = {x["index"]: x["score"] for x in base["items"]}
    c = {x["index"]: x["score"] for x in cand["items"]}
    common = sorted(set(b) & set(c))
    if base["kind"] == "binary":
        return {"kind": "binary", **suite.paired_acc([bool(b[i]) for i in common], [bool(c[i]) for i in common]),
                "pairs": [(bool(b[i]), bool(c[i])) for i in common]}
    r = hard_eval.paired_scores([b[i] for i in common], [c[i] for i in common])
    return {"kind": "score", "n": len(common), "base": sum(b[i] for i in common) / len(common),
            "cand": sum(c[i] for i in common) / len(common), **r}


def compare(base_dir: Path, cand_dir: Path) -> dict:
    from evals import suite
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
               "invalid": bool(sb.get("invalid") or sc.get("invalid"))}
        if name in grades_b and name in grades_c:
            q = paired(grades_b[name], grades_c[name])
            pairs += q.pop("pairs", [])
            if q["p"] < 0.05 and q["losses"] > q["wins"]:
                worse.append(f"{name}: {q['delta']:+.2f} points (p={q['p']:.3g})")
            row["quality"] = q
        rows.append(row)
    pooled = suite.paired_acc([a for a, _ in pairs], [b for _, b in pairs]) if pairs else None
    if pooled and pooled["delta"] < POOLED_FLOOR:
        worse.append(f"pooled: {pooled['delta']:+.2f} points, below {POOLED_FLOOR}")
    graded = any("quality" in r for r in rows)
    return {"base": str(base_dir), "cand": str(cand_dir), "same_spec": same_spec, "cells": rows, "pooled": pooled,
            "worse": worse, "verdict": ("worse" if worse else "not worse") if graded else "not graded"}


def ratio(a: dict, b: dict, key: str) -> float | None:
    return b[key] / a[key] if a.get(key) and b.get(key) else None
