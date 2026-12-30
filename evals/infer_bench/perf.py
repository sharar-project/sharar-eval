"""The performance report of a sized run (`infer-bench run --size quick|full`): the speed table and the frontier.

    sharar-eval infer-bench run --url URL --size quick --engine hibana --engine-version V --out runs/ib/ref
    sharar-eval infer-bench perf runs/ib/ref                              # the table and the points of one run
    sharar-eval infer-bench perf runs/ib/x [runs/ib/y ...] --reference runs/ib/ref [--gate GATE]

Speed table: one line per text and context, one request at a time: decode tok/s, seconds to the first token, accepted
length and the decoded tokens it was read over (under a few thousand it moves by itself); an agent's turns count as a
text. The best and the worst line are named, because a headline is usually the best one. Where the engine reports its
draft rounds (`run --engine-traces`), an agent's tokens are also split into those an n-gram lookup would have copied from the
conversation and new ones (copying.py), beside what that lookup alone would accept: a gain on copied text only is copying.

Frontier: a point per number of agents (agents.py) and, where the sets have them, per kind of session (gather.KINDS), throughput against the speed the slowest tenth of the agents
get over whole turns, waiting and thinking included. First-token time and the decode rate alone are shown beside it and decide nothing. `*` marks the points no other point beats on both. Several runs of one spec are several settings of one engine:
their frontier takes, at each number of agents, the run that is furthest ahead.

One number: at each number of agents, the reference's seconds for the recorded replies over the run's (agents.py), the
same turns paired; over the loads, the geometric mean. With N agents always waiting for a reply, throughput and the speed each
agent sees move together (a point slides along the line throughput = N x speed), so the logarithm of this number is the
mean distance between the two frontiers along those lines. An area under the curve would also grow by stretching either
end of the sweep; this cannot, since the loads and turns are the spec's.

Memory: an engine may spend what it likes under MEMORY_CAP_GIB, the same for every engine and for the reference: weights,
second copies of them, drafter, K/V cache and buffers together, at the peak while the cells run (power.py). A point
over the cap does not count; one whose memory nobody measured gives a speedup but no score.

`score` is that number when the gate given with --gate passed the configuration, and null otherwise; `speedup` is always
there. The interval resamples sessions (turns where a load scores fewer than MIN_SESSIONS): it leaves out what differs from
one launch to the next.
"""
from __future__ import annotations

import json
import math
import random
from pathlib import Path

from evals.infer_bench import agents, metrics, scorecard

DRAWS = 1000
MIN_SESSIONS = 8
KINDS = ("new", "mixed", "copied")  # gather.KINDS, from the least copying to the most
BANDS = ((1, 8), (16, 32), (64, 128))  # K tokens of the final prompt
MEMORY_CAP_GIB = 110.0  # of a GB10's 121.7: the most an engine has held here is 107, and the system and a client need the rest


def text(s: dict) -> str:
    return f"{s['corpus'].rstrip('/').rsplit('/', 1)[-1]} {s['context']}"


def table(cells: dict[str, dict]) -> dict:
    """The speed table's lines, and the names of the fastest and slowest valid ones."""
    rows = [{"text": text(s), "cell": name, "tok_s": s.get("decode_tps"), "ttft_s": s.get("ttft_p50_s"),
             "accept_length": (s.get("spec") or {}).get("accept_length"), "tokens": s.get("output_tokens"),
             "invalid": s.get("invalid")} for name, s in cells.items() if s["dispatch"] == "closed:1" or s.get("agents") == 1]
    rows += [{"text": f"  {kind} text, {'thinking' if part == 'thinking' else 'reply'}", "cell": r["cell"], "tok_s": None, "ttft_s": None,
              "accept_length": x["accept_length"], "ngram": x["ngram_accept_length"], "tokens": x["tokens"], "invalid": r["invalid"]}
             for r in rows if r["text"].endswith(" replay") for part, kinds in (cells[r["cell"]].get("copying") or {}).items()
             for kind, x in kinds.items()]
    ok = [r for r in rows if r["tok_s"] and not r["invalid"]]
    best, worst = (f(ok, key=lambda r: r["tok_s"]) if ok else None for f in (max, min))
    return {"rows": rows, "best": best, "worst": worst}


def over(s: dict, cap: float) -> list[str]:
    held = s.get("engine_memory_gib")
    return [f"held {held:.1f} GiB, over the {cap:g} GiB cap"] if held and held > cap else []


def from_log(cell: Path) -> float | None:
    """The slow agents' speed of a cell run before it was kept there."""
    if not (cell / "requests.jsonl").exists():
        return None
    with open(cell / "requests.jsonl") as f:
        speeds = agents.agent_speeds([r for r in map(json.loads, f) if r["scored"] and not r["error"] and r["chunks"]])
    return round(metrics.percentile(speeds, 10), 2) if speeds else None


def points(name: str, cells: dict[str, dict], cap: float = MEMORY_CAP_GIB) -> list[dict]:
    out = [{"run": name, "agents": s["agents"], "kind": s.get("kind"), "lengths": s.get("lengths"), "copied": s.get("copied"), "tok_s": s["steady_tps"],
            "agent_tok_s": s["agent_tps_p10"] if "agent_tps_p10" in s else from_log(Path(name) / "cells" / key), "decode_p10": s.get("per_request_tps_p10"),
            "ttft_p50_s": s["ttft_p50_s"], "turn_p90_s": s["turn_p90_s"], "cached_share": s["cached_share"],
            "accept_length": (s.get("spec") or {}).get("accept_length"), "reply_ratio": s["reply_ratio"],
            "prompt_p50": s["prompt_p50"], "turns": s["requests"], "memory_gib": s.get("engine_memory_gib"),
            "invalid": [*(s["invalid"] or []), *over(s, cap)] or None, "cell": key}
           for key, s in cells.items() if s["dispatch"].startswith("agents:")]
    return sorted(out, key=lambda p: (KINDS.index(p["kind"]) if p["kind"] in KINDS else -1, int((p["lengths"] or "0k").split("k")[0]), p["agents"]))


def mark(pts: list[dict]) -> None:
    """`frontier` on each point: no other valid point of its kind and lengths of session is at least as good on both axes and better on one."""
    ok = [p for p in pts if not p["invalid"] and p["tok_s"] and p["agent_tok_s"]]
    for p in pts:
        a = (p["tok_s"], p["agent_tok_s"])
        p["frontier"] = p in ok and not any(
            (b := (q["tok_s"], q["agent_tok_s"])) != a and b[0] >= a[0] and b[1] >= a[1] for q in ok if (q["kind"], q["lengths"]) == (p["kind"], p["lengths"]))


def turns(run: Path, cell: str) -> dict[tuple, dict]:
    """Scored turn -> what it adds to the charge (agents.timing)."""
    with open(run / "cells" / cell / "requests.jsonl") as f:
        return {(r["agent"], r["turn"], r["item"], r["target"]): {**agents.timing(r), "task": r["task"], "kind": r.get("kind"), "length": r.get("target_tokens")} for r in map(json.loads, f) if r["scored"]}


def speedup(ref: dict[tuple, dict], cand: dict[tuple, dict], rng: random.Random) -> dict:
    """Reference seconds over candidate seconds for the same work, and the standard error of its logarithm: over sessions,
    whose turns are not independent, or over turns where there are fewer than MIN_SESSIONS of them."""
    if ref.keys() != cand.keys():
        raise SystemExit("infer-bench: the runs did not score the same turns")
    return compare([(ref[k], cand[k]) for k in sorted(ref)], rng)


def compare(pairs: list[tuple[dict, dict]], rng: random.Random) -> dict:
    ratio = lambda ps: agents.work([a for a, _ in ps]) / agents.work([b for _, b in ps])  # noqa: E731
    by: dict[str, list] = {}
    for p in pairs:
        by.setdefault(p[0]["task"], []).append(p)
    units = list(by.values()) if len(by) >= MIN_SESSIONS else [[p] for p in pairs]
    draws = [math.log(ratio([p for u in rng.choices(units, k=len(units)) for p in u])) for _ in range(DRAWS)]
    mean = sum(draws) / DRAWS
    written = [sum(t["tokens"] for t in side) for side in zip(*pairs)]
    return {"ratio": ratio(pairs), "length": written[1] / written[0], "se": math.sqrt(sum((d - mean) ** 2 for d in draws) / (DRAWS - 1))}


def mixes(pairs: list[tuple[dict, dict]]) -> list[dict]:
    """The speedup on each kind and each band of lengths alone, with its interval: another mix of them lands about between them."""
    out = []
    for key, groups in (("kind", {k: {k} for k in KINDS}), ("length", {f"{a}k-{b}k": range(a * 1024, b * 1024 + 1) for a, b in BANDS})):
        for name, inside in groups.items():
            if len(ps := [p for p in pairs if p[0][key] in inside]) > 1:
                x = compare(ps, random.Random(0))
                out.append({"part": name, "turns": len(ps), "ratio": x["ratio"], "ci95": [x["ratio"] * math.exp(z * x["se"]) for z in (-1.96, 1.96)]})
    return out


def perf(runs: list[Path], reference: Path | None = None, gate: dict | None = None, cap: float = MEMORY_CAP_GIB) -> dict:
    loaded = {str(run): scorecard.load(run) for run in runs}
    out = {"runs": [{"run": k, "engine": m["engine"], "engine_version": m.get("engine_version"), "model": m["model"],
                     "spec_hash": m["spec_hash"], "speed": table(c)} for k, (m, c) in loaded.items()]}
    pts = [p for k, (_, c) in loaded.items() for p in points(k, c, cap)]
    mark(pts)
    out.update(points=pts, memory_cap_gib=cap)
    if reference is None:
        return out
    meta, cells = scorecard.load(reference)
    if other := [k for k, (m, _) in loaded.items() if m["spec_hash"] != meta["spec_hash"]]:
        raise SystemExit(f"infer-bench: {other[0]} is another spec than the reference {reference}")
    loads, reasons, paired = [], [], []
    for base in points(str(reference), cells, cap):
        if base["invalid"]:
            raise SystemExit(f"infer-bench: the reference's {base['cell']} is invalid: {'; '.join(base['invalid'])}")
        ref, tried = turns(reference, base["cell"]), []
        for p in (p for p in pts if p["agents"] == base["agents"] and p["cell"] == base["cell"]):
            if p["invalid"]:
                reasons.append(f"{p['run']} {p['cell']}: {'; '.join(p['invalid'])}")
                continue
            tried.append({"run": p["run"], **speedup(ref, turns(Path(p["run"]), base["cell"]), random.Random(0))})
        if tried:
            loads.append({"agents": base["agents"], "kind": base["kind"], "lengths": base["lengths"], **max(tried, key=lambda x: x["ratio"])})
            best = turns(Path(loads[-1]["run"]), base["cell"])
            paired += [(ref[k], best[k]) for k in ref]
        else:
            reasons.append(f"{base['cell']}: no valid run")
    if len(loads) == len(points("", cells)) and loads:
        log = sum(math.log(x["ratio"]) for x in loads) / len(loads)
        half = 1.96 * math.sqrt(sum(x["se"] ** 2 for x in loads)) / len(loads)
        out["speedup"] = {"ratio": math.exp(log), "ci95": [math.exp(log - half), math.exp(log + half)]}
    else:
        out["speedup"] = None
    # every run the frontier draws on has to be the configuration the gate judged
    badges = {k: scorecard.gate_badge(gate, m) for k, (m, _) in loaded.items()}
    failed = {k: b for k, b in badges.items() if not b[0].startswith("@")}
    reasons += [f"{k}: quality {b}: {'; '.join(why)}" for k, (b, why) in failed.items()]
    unmeasured = sorted({p["run"] for p in pts if p["memory_gib"] is None})
    reasons += [f"{k}: memory not measured, so the {cap:g} GiB cap is not checked" for k in unmeasured]
    out.update(reference=str(reference), loads=loads, mixes=mixes(paired), reasons=reasons,
               score=out["speedup"]["ratio"] if out["speedup"] and not failed and not unmeasured else None)
    return out


def render(r: dict) -> str:
    from evals.infer_bench.run import fmt
    lines = []
    for x in r["runs"]:
        t = x["speed"]
        lines += [f"{x['run']}: {x['engine']} {x['engine_version'] or ''} {x['model']} {x['spec_hash']}", "",
                  f"{'one request at a time':<24} {'tok/s':>8} {'first token s':>14} {'accepted':>9} {'n-gram':>7} {'over tokens':>12}"]
        for row in t["rows"]:
            note = "INVALID: " + "; ".join(row["invalid"]) if row["invalid"] else "best" if row is t["best"] else "worst" if row is t["worst"] else ""
            lines.append(f"{row['text']:<24} {fmt(row['tok_s']):>8} {fmt(row['ttft_s'], 2):>14} {fmt(row['accept_length'], 2):>9} {fmt(row.get('ngram'), 2):>7} {row['tokens'] or 0:>12}  {note}".rstrip())
        if t["best"]:
            lines.append(f"best to worst: {t['best']['tok_s'] / t['worst']['tok_s']:.1f}x")
        lines += ["", f"  {'kind':<7} {'lengths':<8} {'agents':>6} {'tok/s':>8} {'slow agents':>11} {'decoding':>8} {'first token s':>14} {'turn p90 s':>11} {'accepted':>9} {'cached':>7} {'reply':>6} {'GiB':>6} {'copied':>7}"]
        for p in (p for p in r["points"] if p["run"] == x["run"]):
            cached = "-" if p["cached_share"] is None else f"{100 * p['cached_share']:.0f}%"
            lines.append(f"{'*' if p['frontier'] else ' '} {p['kind'] or '-':<7} {p['lengths'] or '-':<8} {p['agents']:>6} {fmt(p['tok_s']):>8} {fmt(p['agent_tok_s']):>11} {fmt(p['decode_p10']):>8} "
                         f"{fmt(p['ttft_p50_s'], 2):>14} {fmt(p['turn_p90_s'], 1):>11} {fmt(p['accept_length'], 2):>9} {cached:>7} {fmt(p['reply_ratio'], 2):>6} {fmt(p['memory_gib']):>6} {'-' if p['copied'] is None else format(p['copied'], '.0%'):>7}"
                         + (f"  INVALID: {'; '.join(p['invalid'])}" if p["invalid"] else ""))
        lines.append("")
    if "reference" in r:
        for x in r["loads"]:
            lines.append(f"{x['agents']:>4} agents{''.join(', ' + x[k] for k in ('kind', 'lengths') if x[k])}: x{x['ratio']:.3f} the reference, replies x{x['length']:.2f} as long" + (f" ({x['run']})" if len(r["runs"]) > 1 else ""))
        if s := r["speedup"]:
            lines.append(f"frontier: x{s['ratio']:.3f} the reference [{s['ci95'][0]:.3f}, {s['ci95'][1]:.3f}]")
        if r["mixes"]:
            ahead, behind = [x["part"] for x in r["mixes"] if x["ci95"][0] > 1], [x["part"] for x in r["mixes"] if x["ci95"][1] < 1]
            lines += ["by part:"] + [f"  {x['part']:<8} x{x['ratio']:.3f} [{x['ci95'][0]:.3f}, {x['ci95'][1]:.3f}] over {x['turns']} turns" for x in r["mixes"]]
            lines.append(f"  ahead on {', '.join(ahead)} and behind on {', '.join(behind)}: the order depends on the mix" if ahead and behind else
                         "  no two parts are clearly on different sides of the reference")
        lines.append(f"score: {fmt(r['score'], 3)}" + "".join(f"\n  {w}" for w in r["reasons"]))
    return "\n".join(lines)


def cmd(args) -> int:
    gate, _ = scorecard.load_gate(args.gate)
    r = perf([Path(x) for x in args.run], Path(args.reference) if args.reference else None, gate, args.memory_cap)
    if args.json:
        Path(args.json).write_text(json.dumps(r, indent=1) + "\n")
    print(render(r))
    return 0


def add_parser(sub) -> None:
    p = sub.add_parser("perf", help="a sized run's speed table and frontier, against a reference run")
    p.add_argument("run", nargs="+", help="run directories of one spec: settings whose frontier is taken together")
    p.add_argument("--reference", help="a run of the same spec to measure the frontier against")
    p.add_argument("--gate", help="a gate result for the configuration; without one there is a speedup but no score")
    p.add_argument("--memory-cap", type=float, default=MEMORY_CAP_GIB, help="GiB an engine may hold (default %(default)g)")
    p.add_argument("--json", help="also write the result here")
    p.set_defaults(fn=cmd)
