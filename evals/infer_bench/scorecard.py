"""The scorecard and the RSI objective, over the headline cells of evals/workloads/headline_v2.json (standard, gated at
L2) or headline_quick_v2.json (quick, an inner loop gated at L1), whichever cells the run ran.

    sharar-eval infer-bench run --url URL --preset standard --engine hibana --engine-version V --out runs/ib/std
    sharar-eval infer-bench scorecard runs/ib/std [--gate GATE]
    sharar-eval infer-bench run --url URL --preset rsi --engine hibana --engine-version V --out runs/ib/rsi
    sharar-eval infer-bench rsi runs/ib/rsi --gate GATE [--baseline runs/ib/rsi-main]
    sharar-eval infer-bench run --url URL --preset rsi-quick --engine hibana --engine-version V --out runs/ib/rq

The scorecard is no single number: per headline cell the steady and per-request tok/s, tau, TTFT p50 and a badge,
"@L1" to "@L3" (the level the configuration's gate passed), "not graded" (no gate, or one for another configuration),
or "INVALID" (the cell failed its degeneration guard, or the gate rejected the configuration).

A gate is a JSON file, or a directory holding gate.json (`infer-bench gate --out` writes one), with `verdict` (passed,
passed@Lk, lossless or not worse pass; rejected or worse reject; incomplete gives no level) and `level` (L1-L3). When
it names the configuration it judged (`engine_version` and `model`, or `cand`, a run directory), that must be the
scored run's, else the run is not graded.

`infer-bench rsi RUN` writes RUN/rsi.json (or --out) and prints it:

- `version`, `headline`: this format's and the headline cells' versions
- `run`, `spec_hash`, `split`, `split_key` (the hidden key's fingerprint), `engine`, `engine_version`, `model`
- `gate`: {path, level, verdict, badge} or null; `baseline`: its run directory or null
- `cells`: per headline cell {cell, weight, steady_tps, prefill_tps, decode_tps, score, base_score, ratio, valid, reasons}.
  score is the steady tok/s, or for a cell the headline scores by "prefill_decode" the geometric mean of prefill and
  decode tok/s: RULER's steady rate follows the length of its short answers, not the engine
- `objective_kind`: "geomean_tps" (the weighted geometric mean of the cells' scores) or "geomean_ratio" (of each cell's
  ratio to the baseline's)
- `objective`: that number, or null unless every headline cell is valid, the run is on the hidden split, the baseline
  (when given) is a valid run of the same spec, and the gate passed at the headline's level or better (standard L2,
  quick L1)
- `valid`: objective is not null; `reasons`: why not, empty when valid
"""
from __future__ import annotations

import json
import math
from pathlib import Path

from evals.infer_bench import spec as specs

VERSION = "infer-bench-rsi-v2"
PASS = ("passed", "lossless", "not worse")
REJECT = ("rejected", "worse")
GRADED_LEVELS = ("L1", "L2", "L3")  # L0 locates damage but decides nothing alone


def headline(head: dict | None = None) -> list[dict]:
    """The headline cells, each with the cell name `infer-bench run` gives it."""
    from evals.infer_bench.run import cell_name
    return [{**c, "cell": cell_name(c["corpus"], c["context"], c["dispatch"])} for c in (head or specs.HEADLINE)["cells"]]


def headline_for(meta: dict) -> dict:
    """The headline whose cells the run ran (quick or standard); standard when it ran neither exactly."""
    cells = list(meta.get("spec", {}).get("cells") or [])
    return next((h for h in specs.HEADLINES.values() if cells == list(specs.headline_preset(h)["cells"])), specs.HEADLINE)


def rsi_levels(head: dict) -> tuple[str, ...]:
    """The gate levels an RSI objective accepts: the headline's gate_level or better (standard: L2)."""
    return GRADED_LEVELS[GRADED_LEVELS.index(head.get("gate_level", "L2")):]


def load_gate(path: str | Path | None) -> tuple[dict | None, Path | None]:
    if path is None:
        return None, None
    p = Path(path)
    p = p / "gate.json" if p.is_dir() else p
    if not p.is_file():
        raise SystemExit(f"infer-bench: no gate result at {p}")
    return json.loads(p.read_text()), p


def gate_badge(gate: dict | None, meta: dict) -> tuple[str, list[str]]:
    """The badge a gate gives the run's configuration, and why it gives no level."""
    if gate is None:
        return "not graded", ["no gate given"]
    judged = {k: gate[k] for k in ("engine_version", "model") if k in gate}
    if not judged and gate.get("cand") and (Path(gate["cand"]) / "run.json").is_file():
        cand = json.loads((Path(gate["cand"]) / "run.json").read_text())
        judged = {k: cand.get(k) for k in ("engine_version", "model")}
    other = [k for k, v in judged.items() if v != meta.get(k)]
    if other:
        return "not graded", [f"the gate judged another configuration ({', '.join(other)} differ)"]
    verdict, level = gate.get("verdict"), gate.get("level")
    if verdict in REJECT:
        return "INVALID", [f"the gate rejected the configuration at {level or 'its level'}"]
    if (verdict in PASS or str(verdict).startswith("passed@")) and level in GRADED_LEVELS:
        return f"@{level}", []
    return "not graded", [f"the gate gives no passing level (verdict {verdict!r}, level {level!r})"]


def load(run_dir: Path) -> tuple[dict, dict[str, dict]]:
    from evals.infer_bench.run import load_cells
    if not (run_dir / "run.json").is_file():
        raise SystemExit(f"infer-bench: {run_dir} is not a run directory (no run.json)")
    return json.loads((run_dir / "run.json").read_text()), load_cells(run_dir)


def score(s: dict | None, cell: dict) -> float | None:
    """What a headline cell contributes to the objective: its steady rate, or prefill and decode with equal weight."""
    if cell.get("score") != "prefill_decode":
        return (s or {}).get("steady_tps")
    p, d = (s or {}).get("prefill_tps"), (s or {}).get("decode_tps")
    return round(math.sqrt(p * d), 2) if p and d else None


def cell_reasons(s: dict | None, cell: dict) -> list[str]:
    if s is None:
        return ["not run"]
    if s.get("invalid"):
        return list(s["invalid"])
    return [] if score(s, cell) else ["no steady-state rate" if "score" not in cell else "no prefill and decode rates"]


def scorecard(run_dir: Path, gate: dict | None = None) -> dict:
    meta, got = load(run_dir)
    head = headline_for(meta)
    badge, why = gate_badge(gate, meta)
    rows = []
    for c in headline(head):
        s = got.get(c["cell"])
        reasons = cell_reasons(s, c)
        rows.append({"cell": c["cell"], "weight": c["weight"], "steady_tps": (s or {}).get("steady_tps"),
                     "prefill_tps": (s or {}).get("prefill_tps"), "decode_tps": (s or {}).get("decode_tps"),
                     "per_request_tps_p50": (s or {}).get("per_request_tps_p50"),
                     "tau": ((s or {}).get("spec") or {}).get("accept_length"), "ttft_p50_s": (s or {}).get("ttft_p50_s"),
                     "badge": badge if not reasons else ("not run" if s is None else "INVALID"), "reasons": reasons})
    return {"headline": head["version"], "run": str(run_dir), "engine": meta.get("engine"),
            "engine_version": meta.get("engine_version"), "model": meta.get("model"),
            "split": meta.get("spec", {}).get("split", "public"), "badge": badge, "gate_reasons": why, "cells": rows}


def render(card: dict) -> str:
    from evals.infer_bench.run import fmt
    lines = [f"{card['run']}: {card['engine']} {card['engine_version'] or ''} {card['model']}  "
             f"{card['headline']}, {card['split']} split",
             f"{'cell':<28} {'weight':>6} {'steady t/s':>10} {'req t/s p50':>11} {'tau':>5} {'ttft p50':>8}  badge"]
    for r in card["cells"]:
        notes = "; ".join(r["reasons"])
        lines.append(f"{r['cell']:<28} {r['weight']:>6g} {fmt(r['steady_tps']):>10} {fmt(r['per_request_tps_p50']):>11} "
                     f"{fmt(r['tau'], 2):>5} {fmt(r['ttft_p50_s'], 3):>8}  {r['badge']}" + (f" ({notes})" if notes else ""))
    if card["gate_reasons"]:
        lines.append("accuracy: " + "; ".join(card["gate_reasons"]))
    return "\n".join(lines)


def geomean(values: list[float], weights: list[float]) -> float:
    return math.exp(sum(w * math.log(v) for v, w in zip(values, weights)) / sum(weights))


def rsi(run_dir: Path, gate: dict | None = None, gate_path: Path | None = None, baseline: Path | None = None) -> dict:
    meta, got = load(run_dir)
    sp = meta.get("spec", {})
    base_meta, base = load(baseline) if baseline else (None, {})
    head = headline_for(meta)
    levels = rsi_levels(head)
    badge, why = gate_badge(gate, meta)
    reasons = []
    if sp.get("split") != "hidden":
        reasons.append("the run is not on the hidden split")
    if badge.lstrip("@") not in levels:
        reasons.append(f"accuracy {badge}, not {levels[0]} or better" + (f": {'; '.join(why)}" if why else "")
                       + (f" (gate --level auto --min-level {levels[0]} runs {levels[0]})" if badge.startswith("@") else ""))
    if base_meta and base_meta.get("spec_hash") != meta.get("spec_hash"):
        reasons.append("the baseline is a run of another spec")
    cells = []
    for c in headline(head):
        s, b = got.get(c["cell"]), base.get(c["cell"]) if baseline else None
        bad = cell_reasons(s, c) + ([f"baseline: {r}" for r in cell_reasons(b, c)] if baseline else [])
        mine, theirs = score(s, c), score(b, c)
        cells.append({"cell": c["cell"], "weight": c["weight"],
                      **{k: (s or {}).get(k) for k in ("steady_tps", "prefill_tps", "decode_tps")},
                      "score": mine, "base_score": theirs, "ratio": round(mine / theirs, 4) if mine and theirs else None,
                      "valid": not bad, "reasons": bad})
        reasons += [f"{c['cell']}: {r}" for r in bad]
    key = "ratio" if baseline else "score"
    objective = None if reasons else round(geomean([c[key] for c in cells], [c["weight"] for c in cells]), 4)
    return {"version": VERSION, "headline": head["version"], "run": str(run_dir),
            "spec_hash": meta.get("spec_hash"), "split": sp.get("split", "public"), "split_key": sp.get("split_key"),
            "engine": meta.get("engine"), "engine_version": meta.get("engine_version"), "model": meta.get("model"),
            "gate": {"path": str(gate_path) if gate_path else None, "level": gate.get("level"),
                     "verdict": gate.get("verdict"), "badge": badge} if gate else None,
            "baseline": str(baseline) if baseline else None,
            "objective_kind": "geomean_ratio" if baseline else "geomean_tps", "objective": objective,
            "valid": objective is not None, "reasons": reasons, "cells": cells}
