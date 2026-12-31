"""What a run says: a point per load, and how far a run is ahead of a reference.

    sharar-eval infer-bench report runs/ib/ref                                       # the points of one run
    sharar-eval infer-bench report runs/ib/x [runs/ib/y ...] --reference runs/ib/ref

A frontier is a load swept over numbers of agents: throughput against the speed the slowest tenth of the agents get
(replay.py). `*` marks the points no other point beats on both. Several runs of one spec are several settings of one
engine: at each load the one furthest ahead counts.

One number: at each load, the reference's seconds for the recorded replies over the run's, the same turns paired; over the
loads, the geometric mean. With N agents always waiting for a reply, throughput and the speed each agent sees move together,
so the logarithm of this number is the mean distance between the two frontiers along the lines throughput = N x speed. An
area under the curve would also grow by stretching either end of the sweep; this cannot, since the loads and turns are the
spec's. `score` is that number over the realistic loads, or over all of them in a `fixed` run.

Memory: an engine may spend what it likes under the cap, the same for every engine and for the reference: weights, second
copies of them, drafter, K/V cache and buffers together, at the peak while a load runs (memory.py). A point over the cap does
not count, and where nobody measured there is a speedup but no score.

This is speed alone. A change that can alter the answers has to pass an accuracy suite as well (sharar-eval run).

The interval resamples sessions (turns where a load scores fewer than MIN_SESSIONS): it leaves out what differs from one
launch of the server to the next.
"""
from __future__ import annotations

import json
import math
import random
from pathlib import Path

from evals.infer_bench import replay
from evals.infer_bench.spec import BANDS, KINDS

DRAWS = 1000
MIN_SESSIONS = 8
MEMORY_CAP_GIB = 110.0  # of a GB10's 121.7: the most an engine has held here is 107, and the system and a client need the rest


def load(run: Path, cap: float) -> tuple[dict, dict[str, dict]]:
    """run.json and each load's point, in the order they ran; a point over the memory cap is invalid."""
    meta, points = json.loads((run / "run.json").read_text()), {}
    for name in meta["loads"]:
        if not (path := run / "loads" / name / "point.json").exists():
            raise SystemExit(f"infer-bench: {run} has not finished: {name} is missing (the same command goes on with it)")
        p = json.loads(path.read_text())
        if (held := p["memory_gib"]) and held > cap:
            p["invalid"] = [*(p["invalid"] or []), f"held {held:.1f} GiB, over the {cap:g} GiB cap"]
        points[name] = {**p, "run": str(run), "load": name}
    return meta, points


def mark(points: list[dict]) -> None:
    """`frontier` on each point: no other valid point of its group is at least as good on both axes and better on one."""
    ok = [p for p in points if not p["invalid"]]
    axes = lambda p: (p["tok_s"], p["agent_tok_s"])  # noqa: E731
    for p in points:
        a = axes(p)
        p["frontier"] = p in ok and not any((b := axes(q)) != a and b[0] >= a[0] and b[1] >= a[1] for q in ok if q["group"] == p["group"])


def turns(run: str, name: str) -> dict[tuple, dict]:
    """Scored turn -> what it adds to the charge (replay.timing)."""
    with open(Path(run) / "loads" / name / "requests.jsonl") as f:
        return {(r["agent"], r["turn"], r["item"], r["target"]): {**replay.timing(r), **{k: r[k] for k in ("task", "kind", "length")}}
                for r in map(json.loads, f) if r["scored"]}


def compare(pairs: list[tuple[dict, dict]]) -> dict:
    """Reference seconds over candidate seconds for the same work, and the standard error of its logarithm: over sessions, whose
    turns are not independent, or over turns where there are fewer than MIN_SESSIONS of them."""
    ratio = lambda ps: replay.work([a for a, _ in ps]) / replay.work([b for _, b in ps])  # noqa: E731
    by: dict[str, list] = {}
    for p in pairs:
        by.setdefault(p[0]["task"], []).append(p)
    units = list(by.values()) if len(by) >= MIN_SESSIONS else [[p] for p in pairs]
    rng = random.Random(0)
    draws = [math.log(ratio([p for u in rng.choices(units, k=len(units)) for p in u])) for _ in range(DRAWS)]
    mean = sum(draws) / DRAWS
    written = [sum(t["tokens"] for t in side) for side in zip(*pairs)]
    return {"ratio": ratio(pairs), "turns": len(pairs), "length": written[1] / written[0],
            "se": math.sqrt(sum((d - mean) ** 2 for d in draws) / (DRAWS - 1))}


def interval(ratio: float, se: float) -> list[float]:
    return [ratio * math.exp(z * se) for z in (-1.96, 1.96)]


def together(loads: list[dict]) -> dict:
    """The geometric mean over loads."""
    ratio = math.exp(sum(math.log(x["ratio"]) for x in loads) / len(loads))
    return {"ratio": ratio, "ci95": interval(ratio, math.sqrt(sum(x["se"] ** 2 for x in loads)) / len(loads))}


def parts(pairs: list[tuple[dict, dict]]) -> list[dict]:
    """The speedup on each kind and each band of lengths alone: another mix of them lands about between them."""
    out = []
    for key, groups in (("kind", {k: {k} for k in KINDS}), ("length", {f"{a}k-{b}k": range(a * 1024, b * 1024 + 1) for a, b in BANDS})):
        for name, inside in groups.items():
            if len(ps := [p for p in pairs if p[0][key] in inside]) > 1:
                x = compare(ps)
                out.append({"part": name, **x, "ci95": interval(x["ratio"], x["se"])})
    return out


def report(runs: list[Path], reference: Path | None = None, cap: float = MEMORY_CAP_GIB) -> dict:
    loaded = [load(run, cap) for run in runs]
    points = [p for _, ps in loaded for p in ps.values()]
    mark(points)
    out = {"runs": [{k: m[k] for k in ("engine", "engine_version", "model", "spec_hash")} | {"run": str(run)} for run, (m, _) in zip(runs, loaded)],
           "points": points, "memory_cap_gib": cap}
    if reference is None:
        return out
    meta, base = load(reference, cap)
    if other := [r["run"] for r in out["runs"] if r["spec_hash"] != meta["spec_hash"]]:
        raise SystemExit(f"infer-bench: {other[0]} is another spec than the reference {reference}")
    loads, reasons, realistic = [], [], []
    for name, b in base.items():
        if b["invalid"]:
            raise SystemExit(f"infer-bench: the reference's {name} is invalid: {'; '.join(b['invalid'])}")
        ref, tried = turns(b["run"], name), []
        for p in (p for p in points if p["load"] == name):
            if p["invalid"]:
                reasons.append(f"{p['run']} {name}: {'; '.join(p['invalid'])}")
                continue
            cand = turns(p["run"], name)
            if cand.keys() != ref.keys():
                raise SystemExit(f"infer-bench: {p['run']} and the reference did not score the same turns of {name}")
            pairs = [(ref[k], cand[k]) for k in sorted(ref)]
            tried.append(({"load": name, "group": b["group"], "agents": b["agents"], "run": p["run"], **compare(pairs)}, pairs))
        if tried:
            best, pairs = max(tried, key=lambda x: x[0]["ratio"])
            loads.append(best)
            realistic += pairs if b["group"] == "realistic" else []
        else:
            reasons.append(f"{name}: no valid run")
    groups = {g: together([x for x in loads if x["group"] == g]) for g in dict.fromkeys(x["group"] for x in loads)}
    headline = [n for n, b in base.items() if b["group"] == "realistic"] or list(base)
    counted = [x for x in loads if x["load"] in headline]
    speedup = together(counted) if len(counted) == len(headline) else None
    unmeasured = sorted({p["run"] for p in points if p["load"] in headline and p["memory_gib"] is None})
    reasons += [f"{run}: memory not measured, so the {cap:g} GiB cap is not checked" for run in unmeasured]
    return {**out, "reference": str(reference), "loads": loads, "groups": groups, "parts": parts(realistic), "speedup": speedup,
            "score": speedup["ratio"] if speedup and not unmeasured else None, "reasons": reasons}


def fmt(v, digits: int = 1) -> str:
    return "-" if v is None else f"{v:.{digits}f}"


def times(x: dict) -> str:
    return f"x{x['ratio']:.3f} [{x['ci95'][0]:.3f}, {x['ci95'][1]:.3f}]"


HEADER = (f"  {'load':<20} {'turns':>5} {'tok/s':>7} {'slow agents':>11} {'decoding':>8} {'first token s':>13} {'accepted':>8} {'cached':>6} "
          f"{'reply':>5} {'GiB':>6} {'minutes':>7}")


def row(p: dict) -> str:
    cached = None if p["cached_share"] is None else 100 * p["cached_share"]
    return (f"{'*' if p.get('frontier') else ' '} {p['load']:<20} {p['turns']:>5} {fmt(p['tok_s']):>7} {fmt(p['agent_tok_s']):>11} {fmt(p['decode_tok_s']):>8} "
            f"{fmt(p['ttft_p50_s'], 2):>13} {fmt((p['speculation'] or {}).get('accept_length'), 2):>8} {fmt(cached, 0) + ('' if cached is None else '%'):>6} "
            f"{fmt(p['reply_ratio'], 2):>5} {fmt(p['memory_gib']):>6} {p['seconds'] / 60:>7.1f}" + (f"  INVALID: {'; '.join(p['invalid'])}" if p["invalid"] else ""))


def render(r: dict) -> str:
    lines = []
    for x in r["runs"]:
        lines += [f"{x['run']}: {x['engine']} {x['engine_version']} {x['model']} {x['spec_hash']}", HEADER, *(row(p) for p in r["points"] if p["run"] == x["run"]), ""]
    if "reference" not in r:
        return "\n".join(lines[:-1])
    for x in r["loads"]:
        lines.append(f"{x['load']:<20} x{x['ratio']:.3f} the reference, replies x{x['length']:.2f} as long" + (f" ({x['run']})" if len(r["runs"]) > 1 else ""))
    if len(r["groups"]) > 1:
        lines += ["frontiers:"] + [f"  {g:<18} {times(x)}" for g, x in r["groups"].items()]
    if r["parts"]:
        ahead, behind = [x["part"] for x in r["parts"] if x["ci95"][0] > 1], [x["part"] for x in r["parts"] if x["ci95"][1] < 1]
        lines += ["realistic loads by part:"] + [f"  {x['part']:<18} {times(x)} over {x['turns']} turns" for x in r["parts"]]
        lines.append(f"  ahead on {', '.join(ahead)} and behind on {', '.join(behind)}: the order depends on the mix" if ahead and behind else
                     "  no two parts are clearly on different sides of the reference")
    if r["speedup"]:
        lines.append(f"speedup: {times(r['speedup'])}")
    lines.append(f"score: {fmt(r['score'], 3)} (speed alone: answers are not graded here)" + "".join(f"\n  {w}" for w in r["reasons"]))
    return "\n".join(lines)


def cmd(args) -> int:
    r = report([Path(x) for x in args.run], Path(args.reference) if args.reference else None, args.memory_cap)
    if args.json:
        Path(args.json).write_text(json.dumps(r, indent=1) + "\n")
    print(render(r))
    return 0


def add_parser(sub) -> None:
    p = sub.add_parser("report", help="a run's points, and the frontier against a reference run")
    p.add_argument("run", nargs="+", help="run directories of one spec: settings whose frontier is taken together")
    p.add_argument("--reference", help="a run of the same spec to measure the frontier against")
    p.add_argument("--memory-cap", type=float, default=MEMORY_CAP_GIB, help="GiB an engine may hold (default %(default)g)")
    p.add_argument("--json", help="also write the result here")
    p.set_defaults(fn=cmd)
