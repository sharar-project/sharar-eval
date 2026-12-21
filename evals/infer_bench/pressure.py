"""`infer-bench pressure RUN [LOADED]`: correctness under load, paired.

Greedy output changes with batch shape (docs/infer-bench.md#batch-invariance), so quality under load is judged
statistically, not by identity. Every graded cell under load (any dispatch but closed:1) is paired item by item
(grade.paired) with the cell of the same corpus and context at closed:1: within RUN (the `pressure` preset runs both),
or, given LOADED, RUN's closed:1 cells with LOADED's cells, two runs that must send the same requests but for dispatch
(the same split under the same key included); an index holding another item in the two cells is not a pair.
The verdict is compare's: worse when a pair is significantly worse (p < 0.05, more losses than wins) or the pooled
right/wrong difference is below -2.0 points; the pooled interval's half-width is the loss the run can see.
"""
from __future__ import annotations

import json
from pathlib import Path

from evals.infer_bench import grade

UNLOADED = "closed:1"
# what both runs must share: how requests are sent, and which item each index holds (split, key, per-corpus fields)
SAME = ("sampling", "seed", "thinking", "max_tokens", "extra", "split", "split_key", "corpus_fields")


def pairs(unloaded: dict[str, dict], loaded: dict[str, dict]) -> list[tuple[str, str]]:
    """(unloaded cell, loaded cell) names, matched by corpus and context, from cell.json summaries."""
    base = {(c["corpus"], c["context"]): name for name, c in unloaded.items() if c.get("dispatch") == UNLOADED}
    return [(base[(c["corpus"], c["context"])], name) for name, c in sorted(loaded.items())
            if c.get("dispatch") != UNLOADED and (c["corpus"], c["context"]) in base]


def pressure(run: Path, loaded_run: Path | None = None) -> dict:
    from evals import suite
    from evals.infer_bench.run import load_cells
    other = loaded_run or run
    if loaded_run:
        a, b = (json.loads((d / "run.json").read_text()) for d in (run, loaded_run))
        diff = [k for k in SAME if a["spec"].get(k) != b["spec"].get(k)] + [k for k in ("engine", "model") if a.get(k) != b.get(k)]
        if diff:
            raise SystemExit(f"infer-bench: {run} and {loaded_run} differ in {', '.join(diff)}: not paired")
    grades_u, grades_l = grade.grade_run(run), grade.grade_run(other)
    rows, flat, worse = [], [], []
    for u, l in pairs(load_cells(run), load_cells(other)):
        if u not in grades_u or l not in grades_l:
            continue
        q = grade.paired(grades_u[u], grades_l[l])
        flat += q.pop("pairs", [])
        if q["p"] < 0.05 and q["losses"] > q["wins"]:
            worse.append(f"{l}: {q['delta']:+.2f} points against {u} (p={q['p']:.3g})")
        rows.append({"unloaded": u, "loaded": l, "quality": q})
    pooled = suite.paired_acc([a for a, _ in flat], [b for _, b in flat]) if flat else None
    if pooled and pooled["delta"] < grade.POOLED_FLOOR:
        worse.append(f"pooled: {pooled['delta']:+.2f} points, below {grade.POOLED_FLOOR}")
    return {"run": str(run), "loaded_run": str(other), "pairs": rows, "pooled": pooled, "worse": worse,
            "verdict": ("worse under load" if worse else "not worse under load") if rows else "no graded pairs"}
