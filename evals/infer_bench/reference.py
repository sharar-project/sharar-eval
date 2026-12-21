"""The degeneration guard's checks against a reference run: a run of the same spec, typically main's.

Requests pair by position (the same index is the same item in two runs of one spec; a pair whose item ids differ, or
whose reference request failed, is not judged). Per request: "early" when the reply ran far shorter than the
reference's, "long" when far longer. Per cell: tau far above the reference's marks it invalid. The request flags join
the cell's own (metrics.guard) under the same INVALID_SHARE rule. `infer-bench run --reference RUN` applies them as
each cell ends; `infer-bench report RUN --reference BASE` applies them again from the logs, after the fact. Sessions
cells replay recorded lengths (ignore_eos), so they have nothing to compare.
"""
from __future__ import annotations

import json
from pathlib import Path

from evals.infer_bench import metrics

EARLY_SHARE = 0.25  # under a quarter of the reference's tokens: stopped where the reference kept going
EARLY_MIN = 64  # judged only where the reference ran this long: short answers vary by a few tokens
LONG_RATIO = 4.0  # over 4x the reference's tokens: a loop or filler past where the reference stopped
LONG_MIN = 64  # and this many tokens more, so 5 -> 21 tokens is not a flag
TAU_RATIO = 1.5  # tau this far above the reference's: degenerate text is easy to draft


def same_spec(run: Path, ref: Path) -> None:
    a, b = (json.loads((d / "run.json").read_text())["spec_hash"] for d in (run, ref))
    if a != b:
        raise SystemExit(f"infer-bench: the reference {ref} is another spec ({b}, not {a})")


def log(cell: Path) -> list[dict]:
    return [json.loads(x) for x in (cell / "requests.jsonl").read_text().splitlines() if x.strip()]


def request_flags(recs: list[dict], refs: list[dict]) -> dict[int, list[str]]:
    """Flags by position: each request against the reference's request at its index."""
    by_index = {r["index"]: r for r in refs}
    out = {}
    for i, r in enumerate(recs):
        ref = by_index.get(r["index"])
        if not ref or ref.get("error") or r.get("error") or ref.get("item") != r.get("item"):
            continue
        mine, theirs = metrics.tokens(r), metrics.tokens(ref)
        if theirs >= EARLY_MIN and mine < EARLY_SHARE * theirs:
            out[i] = ["early"]
        elif mine > LONG_RATIO * theirs and mine - theirs >= LONG_MIN:
            out[i] = ["long"]
    return out


def tau_reason(cell: dict, ref: dict) -> str | None:
    mine, theirs = ((c.get("spec") or {}).get("accept_length") for c in (cell, ref))
    if mine and theirs and mine > TAU_RATIO * theirs:
        return f"tau {mine:.2f} over {TAU_RATIO}x the reference's {theirs:.2f}"
    return None


def guard_reason(reason: str) -> bool:
    """A reason metrics.guard or this module gave, so recomputed when the reference checks are applied."""
    return reason.endswith(("requests failed", "replies flagged")) or reason.startswith("tau ")


def apply(cell: dict, recs: list[dict], ref_run: Path) -> dict:
    """The cell's summary with the reference's checks: flag counts and invalid reasons recomputed over its log."""
    ref_dir = ref_run / "cells" / cell["cell"]
    if not (ref_dir / "requests.jsonl").exists() or not (ref_dir / "cell.json").exists():
        return {**cell, "reference": None}
    flagged, reasons = metrics.guard(recs, request_flags(recs, log(ref_dir)))
    reasons += [r for r in cell.get("invalid") or [] if not guard_reason(r)]
    if tau := tau_reason(cell, json.loads((ref_dir / "cell.json").read_text())):
        reasons.append(tau)
    return {**cell, "flagged": metrics.flag_counts(flagged), "invalid": reasons or None, "reference": str(ref_run)}
