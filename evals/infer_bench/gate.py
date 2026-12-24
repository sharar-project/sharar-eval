"""The lossy-option gate: a baseline and a candidate run at an accuracy level, graded from their logs, and a verdict.

    sharar-eval infer-bench gate --url URL --candidate-url URL2 --engine hibana --base-version main@abc \
        --cand-version "main@abc kv-fp8" --method kv-cache --level auto --out runs/ib/gate-kv-fp8
    sharar-eval infer-bench gate --base runs/ib/l1-base --cand runs/ib/l1-cand --level L1 --method weight-quant
    sharar-eval infer-bench gate --cand runs/ib/l1-cand --level L1          # the base: the stored run of its spec

With URLs the gate runs both arms at each level into `<out>/<level>/base` and `<out>/<level>/cand` (a rerun resumes),
reusing a stored baseline of the same spec hash, engine, version and model instead of running the base again, and
storing a base it ran (evals/infer_bench/baselines.py). `--method` adds the tasks its kind of method must pass to
whatever level runs (docs/infer-bench.md, "Required tasks by kind of method"); a corpus whose data is missing is
skipped with a note, and the verdict then says it did not run.

Verdict, the rules of Hibana's tools/lossy_gate.py over the paired cells of grade.compare:
  lossless   no cell and not the pooled right/wrong set differ (p >= 0.05 either way), and the pooled interval lies
             within the level's floor: 1.96 x sqrt(d / n) with n its pooled items and d = 5% of answers changed
             (docs/infer-bench.md, "Accuracy levels"). Needs no speed gain.
  rejected   any of: a cell significantly worse (p < 0.05, more losses than wins), the pooled set significantly
             worse, the pooled difference below -2.0 points, or the speed gain not above the noise (--speed-floor).
             Where the candidate's answers are significantly longer (length.py: the pooled ratio's interval lies above
             1), the gain judged is the net one, tok/s ratio over token ratio: the time an answer takes. Shorter answers
             earn nothing, since a cut-off answer is short too.
  passed@Lk  not rejected otherwise.
  incomplete a level or required task did not run (data missing), no cell was graded, or no valid cell has a speed.
`--level auto` escalates L1 -> L2 -> L3 while the result is close: not rejected and the pooled interval still allows a
loss of more than 1.0 point (Hibana's screen rule). It stops at the first decisive level, but not below `--min-level`
unless rejected: a gate meant for `infer-bench rsi`, which takes L2 or L3 only, gives `--min-level L2`.
"""
from __future__ import annotations

import json
import math
from pathlib import Path

from evals.infer_bench import baselines, corpora, grade, length
from evals.infer_bench import spec as specs

LEVELS = ("L1", "L2", "L3")
LONG = ("ruler", "mrcr", "longproc")
METHODS = {"kv-cache": LONG, "sparse-attention": LONG, "weight-quant": ("mmlupro", "gpqa"),
           "relaxed-acceptance": ("math500", "mmlupro-think", "mmlupro-sampled", "gpqa-sampled"), "other": ()}
# Requests for a required corpus a level does not hold: every item of the split's pool once (MMLU-Pro's pool: 100 per
# category, as Hibana's hard battery), but RULER's 120 per length and MMLU-Pro's 280 with thinking on, as L2.
REQUIRED_REQUESTS = {"ruler": 120, "mrcr": "all", "longproc": "all", "mmlupro": "all", "gpqa": "all", "math500": "all",
                     "mmlupro-think": 280, "mmlupro-sampled": 280, "gpqa-sampled": "all"}
CHANGED = 0.05  # the share of changed answers a level's floor is stated at
TIGHT_MARGIN = 1.0  # points: a pooled interval reaching below -1.0 is close, and the next level is run
# Two runs of one configuration on a GB10 read steady ratios of 1.04-1.11 at 40-80 requests a cell: a gain at or under
# 1.11 cannot be told from the instrument's own noise, so a lossy option does not pay for itself there.
SPEED_FLOOR = 1.11


def expected(level: str, method: str) -> list[str]:
    """The corpora a level must grade: its own, then those the method requires."""
    return list(dict.fromkeys([*specs.PRESETS[level]["corpus"], *METHODS[method]]))


def missing_data(corpus: str, contexts: tuple[str, ...]) -> str | None:
    """Why a corpus cannot run here, or None."""
    if not corpora.known(corpus):
        return "not a corpus of this sharar-eval"
    wanted = corpora.contexts(corpus, contexts)
    if not wanted:
        return f"supports none of the contexts {','.join(contexts)}"
    for context in wanted:
        try:
            corpora.items(corpus, context, 1, "probe")
        except SystemExit as exc:
            return str(exc)
    return None


def plan(level: str, method: str) -> tuple[dict, dict[str, str]]:
    """The spec overrides of a level with the method's corpora, and the corpora skipped with the reason."""
    preset = specs.PRESETS[level]
    skipped = {c: why for c in expected(level, method) if (why := missing_data(c, preset["context"]))}
    corpus = tuple(c for c in expected(level, method) if c not in skipped)
    requests = {c: preset["requests"].get(c) or REQUIRED_REQUESTS[c] for c in corpus}
    return {"corpus": corpus, "requests": requests}, skipped


def speed_gain(cmp: dict) -> float | None:
    """Geometric mean over valid cells of the steady-state ratio, or the per-request ratio where a cell has no window."""
    ratios = [r for c in cmp["cells"] if not c["invalid"] and (r := c["steady_ratio"] or c["request_ratio"])]
    return math.exp(sum(map(math.log, ratios)) / len(ratios)) if ratios else None


def verdict(cmp: dict, level: str, want: list[str], corpus_of: dict[str, str], speed_floor: float = SPEED_FLOOR,
            skipped: dict[str, str] | None = None) -> dict:
    """The gate's verdict on one level's comparison (the rules in the module docstring)."""
    graded = [c for c in cmp["cells"] if "quality" in c]
    ran = {corpus_of.get(c["cell"]) for c in graded}
    missing = [c for c in want if c not in ran]
    pooled, gain = cmp["pooled"], speed_gain(cmp)
    longer = cmp.get("length")
    net = gain / longer["ratio"] if gain and length.longer(longer) else gain
    floor = 100 * 1.96 * math.sqrt(CHANGED / pooled["n"]) if pooled else None
    bad = [f"{c['cell']} {q['delta']:+.2f} points (p {q['p']:.3g})" for c in graded
           if (q := c["quality"])["p"] < 0.05 and q["losses"] > q["wins"]]
    if pooled and pooled["p"] < 0.05 and pooled["losses"] > pooled["wins"]:
        bad.append(f"pooled {pooled['delta']:+.2f} points (p {pooled['p']:.3g})")
    if pooled and pooled["delta"] < grade.POOLED_FLOOR:
        bad.append(f"pooled loss {pooled['delta']:+.2f} points exceeds {-grade.POOLED_FLOOR:.1f}")
    differ = any(c["quality"]["p"] < 0.05 for c in graded) or bool(pooled and pooled["p"] < 0.05)
    lossless = bool(graded) and not differ and floor is not None and -floor <= pooled["ci95"][0] <= pooled["ci95"][1] <= floor
    reasons = ["significantly worse: " + "; ".join(bad)] if bad else []
    if not lossless and net is not None and net <= speed_floor:
        reasons.append(f"no speed gain beyond the noise: x{net:.3f}, not above x{speed_floor:.2f}"
                       + (f" (x{gain:.3f} in tok/s, over answers {length.text(longer)} as long)" if net != gain else ""))
    if reasons:
        v = "rejected"
    elif not graded:
        v, reasons = "incomplete", ["no cell graded in both runs"]
    elif missing:
        v = "incomplete"
    elif lossless:
        v = "lossless"
        reasons.append(f"no cell and not the pooled set differ (p >= 0.05); lossless within +-{floor:.2f} points at {level}")
    elif gain is None:
        v, reasons = "incomplete", ["no valid cell has a speed ratio"]
    else:
        v = f"passed@{level}"
        reasons.append(f"loss not significant: pooled {pooled['delta']:+.2f} points "
                       f"[{pooled['ci95'][0]:+.2f}, {pooled['ci95'][1]:+.2f}]" if pooled else "no cell significantly worse")
    if missing:
        reasons.append("not run, so not passed: " + ", ".join(f"{c} ({(skipped or {}).get(c, 'no graded cell')})"
                                                              for c in missing))
    if other := [c["cell"] for c in graded if c.get("same_prompts") is False]:
        reasons.append(f"the arms sent different prompts (their tags differ) in {', '.join(other)}: more noise in the pairs")
    if wordy := [f"{c['cell']} {length.text(c['length'])}" for c in cmp["cells"] if length.longer(c.get("length"))]:
        reasons.append("longer answers: " + "; ".join(wordy))
    return {"level": level, "verdict": v, "reasons": reasons, "speed": gain, "net_speed": net, "length": longer, "floor": floor, "missing": missing,
            "close": close(v, pooled)}


def close(v: str, pooled: dict | None) -> bool:
    """Escalate unless the level rejects or its pooled interval already excludes a loss beyond TIGHT_MARGIN."""
    return v != "rejected" and pooled is not None and pooled["ci95"][0] < -TIGHT_MARGIN


def judge(base: Path, cand: Path, level: str, method: str, speed_floor: float, skipped: dict | None = None) -> tuple[dict, dict]:
    from evals.infer_bench.run import load_cells
    cmp = grade.compare(base, cand)
    if not cmp["same_spec"]:
        raise SystemExit(f"infer-bench: {base} and {cand} are runs of different specs; the gate pairs only one spec")
    corpus_of = {name: c.get("corpus") for name, c in load_cells(cand).items()}
    return cmp, verdict(cmp, level, expected(level, method), corpus_of, speed_floor, skipped)


def arm(args, url: str, version: str, out: Path, level: str, overrides: dict, tag: str | None = None) -> None:
    from evals.infer_bench import run
    argv = ["run", "--url", url, "--out", str(out), "--preset", level, "--corpus", ",".join(overrides["corpus"]),
            "--requests", ",".join(f"{k}={v}" for k, v in overrides["requests"].items()), "--engine", args.engine,
            "--engine-version", version]
    for flag, value in (("--model", args.model), ("--api-key", args.api_key), ("--tag", tag)):
        argv += [flag, value] if value else []
    run.main(argv)


def live_level(args, level: str, store: Path) -> tuple[Path, Path, dict]:
    from evals.infer_bench import run
    overrides, skipped = plan(level, args.method)
    for c, why in skipped.items():
        print(f"gate {level}: skipping {c}: {why}", flush=True)
    if not overrides["corpus"]:
        raise SystemExit(f"infer-bench: no corpus of {level} can run here")
    s = specs.build(level, **overrides)
    model = args.model or run.served_model(args.url, args.api_key)
    found = baselines.find(store, s.digest(), engine=args.engine, engine_version=args.base_version, model=model)
    if found:
        base = found[0]
        print(f"gate {level}: base {base} (stored, spec {s.digest()})", flush=True)
    else:
        base = Path(args.out) / level / "base"
        arm(args, args.url, args.base_version, base, level, overrides)
        print(f"gate {level}: base stored at {baselines.save(store, base)}", flush=True)
    cand = Path(args.out) / level / "cand"
    arm(args, args.candidate_url, args.cand_version, cand, level, overrides,
        None if args.candidate_url == args.url else baselines.meta(base)["tag"])
    return base, cand, skipped


def line(r: dict) -> str:
    extra = [f"speed x{r['speed']:.3f}" if r["speed"] else "speed -",
             *([f"length {length.text(r['length'])}"] if r.get("length") else []),
             f"floor +-{r['floor']:.2f} points" if r["floor"] is not None else "no pooled set"]
    return f"{r['level']}: {r['verdict']} ({', '.join(extra)})" + "".join(f"\n  {x}" for x in r["reasons"])


def gate_cmd(args) -> int:
    store = Path(args.baselines) if args.baselines else baselines.default_store()
    if args.url:
        if not (args.candidate_url and args.out and args.base_version):
            raise SystemExit("infer-bench gate: --url needs --candidate-url, --base-version and --out")
        levels = LEVELS if args.level == "auto" else (args.level,)
    else:
        if not args.cand or args.level == "auto":
            raise SystemExit("infer-bench gate: give --url and --candidate-url, or --cand RUN [--base RUN] with "
                             "--level L1|L2|L3")
        levels = (args.level,)
    results = []
    for level in levels:
        if args.url:
            base, cand, skipped = live_level(args, level, store)
        else:
            cand, skipped = Path(args.cand), None
            base = Path(args.base) if args.base else baselines.base_for(store, cand, args.base_version)
        cmp, r = judge(base, cand, level, args.method, args.speed_floor, skipped)
        results.append({**r, "base": str(base), "cand": str(cand), "skipped": skipped or {}})
        if args.out:
            (Path(args.out) / level).mkdir(parents=True, exist_ok=True)
            (Path(args.out) / level / "compare.json").write_text(json.dumps(cmp, indent=1) + "\n")
        print(line(r), flush=True)
        if not r["close"] and (r["verdict"] == "rejected" or LEVELS.index(level) >= LEVELS.index(args.min_level)):
            break
    final = results[-1]
    if final["close"]:
        final["reasons"].append(f"close: the pooled interval still allows a loss beyond {TIGHT_MARGIN} point"
                                + (f"; {LEVELS[LEVELS.index(final['level']) + 1]} would decide"
                                   if final["level"] != LEVELS[-1] else ""))
    if args.out:
        Path(args.out).mkdir(parents=True, exist_ok=True)
        meta = Path(final["cand"]) / "run.json"
        cand = json.loads(meta.read_text()) if meta.is_file() else {}
        # the configuration judged, so a scorecard badges only runs of that engine version and model
        (Path(args.out) / "gate.json").write_text(json.dumps(
            {"method": args.method, "verdict": final["verdict"], "level": final["level"], "cand": final["cand"],
             "engine_version": cand.get("engine_version"), "model": cand.get("model"), "levels": results},
            indent=1) + "\n")
    print(f"gate: {final['verdict']} at {final['level']}" + (f"; {final['reasons'][-1]}" if final["close"] else ""))
    return 0


def add_parser(sub) -> None:
    g = sub.add_parser("gate", help="baseline and candidate at an accuracy level, escalating while close: a verdict")
    g.add_argument("--url", help="the baseline's server (with --candidate-url: run both arms)")
    g.add_argument("--candidate-url", help="the candidate's server")
    g.add_argument("--base", help="a finished baseline run (default: the stored run of the candidate's spec)")
    g.add_argument("--cand", help="a finished candidate run: judge it without running anything")
    g.add_argument("--level", choices=(*LEVELS, "auto"), default="auto")
    g.add_argument("--min-level", choices=LEVELS, default="L1",
                   help="with --level auto: run at least to this level unless rejected (L2 for an RSI objective)")
    g.add_argument("--method", choices=list(METHODS), default="other", help="adds the tasks this kind of method must pass")
    g.add_argument("--out", help="run directories per level, compare.json per level and gate.json")
    g.add_argument("--engine", default="openai", help="an engine of evals/workloads/bench_v1.json")
    g.add_argument("--base-version", help="the baseline's engine version and configuration (keys the stored baseline)")
    g.add_argument("--cand-version", default="candidate", help="the candidate's engine version and configuration")
    g.add_argument("--model", help="served model name (default: the first of the baseline's /v1/models)")
    g.add_argument("--api-key")
    g.add_argument("--baselines", help="the baseline store (default: $HIBANA_RESULTS/infer-bench/baselines)")
    g.add_argument("--speed-floor", type=float, default=SPEED_FLOOR, help="the speed ratio a passed option must exceed")
    g.set_defaults(fn=gate_cmd)
