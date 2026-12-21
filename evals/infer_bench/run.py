"""The infer-bench command: run a spec's cells into one run directory, list presets, report runs.

    sharar-eval infer-bench run --url URL --preset smoke --out runs/ib/x
    sharar-eval infer-bench run --url URL --preset speed --corpus code,ruler --context 32k --dispatch closed:1,closed:8 \
        --sampling 1.0,0.95,20 --thinking on --engine hibana --engine-version "main@abc1234 fast" --out runs/ib/x
    sharar-eval infer-bench report runs/ib/x [runs/ib/base]
    sharar-eval infer-bench run --url URL --preset L1 --out runs/ib/l1-cand      # graded corpora, every item once
    sharar-eval infer-bench grade runs/ib/l1-cand                                 # after the run, no server needed
    sharar-eval infer-bench compare runs/ib/l1-base runs/ib/l1-cand               # paired, with a verdict
    sharar-eval infer-bench run --url URL --preset smoke --measure power,memory --engine-pid PID --out runs/ib/x
    sharar-eval infer-bench check --url URL --engine sglang                       # the engine contract, before a run
    sharar-eval infer-bench l0 --url BASE --cand-url CAND                         # KL and argmax agreement, per domain
    sharar-eval infer-bench list

A run directory holds one spec (run.json records it and its hash; a later run into it must have the same hash) and per
cell `cells/<corpus>-<context>-<dispatch>/`: requests.jsonl (the log: per request the item id, the prompt's sha256,
the request fields but the messages, the stream's timings, the reply, usage and finish reason) and cell.json (the
summary). A finished cell is skipped on a rerun, so an interrupted run resumes. Before each cell the engine's prefix
cache is flushed where the engine registry (evals/workloads/bench_v1.json) gives an endpoint; every request opens
with its own tag either way. Speculation counters are read per --engine (evals/infer_bench/speculation.py: Hibana,
vLLM server-wide around each cell; SGLang, llama.cpp per request): accept_length is the mean tokens a request emits
per verify round over the cell (tau), None where the engine does not expose it. run.json carries the cheap subset of
`check` (contract), and with --measure each cell its power, energy, tok/J and peak memory (power.py).
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
import threading
import time
from pathlib import Path

from evals import bench, suite
from evals.infer_bench import check, client, corpora, metrics, power, sessions, speculation
from evals.infer_bench import spec as specs

WARMUP = "Say hello in one short sentence."


def csv(text: str) -> tuple[str, ...]:
    return tuple(x.strip() for x in text.split(",") if x.strip())


def counts(text: str) -> dict:
    """"300" (every corpus) or "gsm8k=300,ruler=24"."""
    if text.isdigit():
        return {"*": int(text)}
    return {k: int(v) for k, v in (x.split("=") for x in csv(text))}


def cells(spec: specs.Spec) -> list[tuple[str, str, str]]:
    out = []
    for corpus in spec.corpus:
        if sessions.is_session_corpus(corpus):
            out += [(corpus, "replay", d) for d in spec.dispatch if d.startswith("sessions:")]
            continue
        if not corpora.known(corpus):
            raise SystemExit(f"infer-bench: unknown corpus {corpus!r} (known: {', '.join([*corpora.SHORT, *corpora.GRADED, *corpora.LONG])})")
        for context in corpora.contexts(corpus, spec.context):
            out += [(corpus, context, d) for d in spec.dispatch if not d.startswith("sessions:")]
    if not out:
        raise SystemExit("infer-bench: no cells: sessions dispatch takes the agent corpora (agent, recorded:<dir>), "
                         "closed:N the others")
    return out


def cell_name(corpus: str, context: str, dispatch: str) -> str:
    if corpus.startswith("recorded:"):
        corpus = "recorded-" + Path(corpus.split(":", 1)[1]).name
    return f"{corpus}-{context}-{dispatch.replace(':', '').replace('/', 'x')}"


def item_seed(spec: specs.Spec, item_id: str) -> int:
    """The same item gets the same seed in every run of a spec's seed, so sampled runs pair by item."""
    return int.from_bytes(hashlib.sha256(f"{spec.seed}:{item_id}".encode()).digest()[:4], "big")


def body(spec: specs.Spec, model: str, item: dict) -> dict:
    b = {"model": model, "messages": [{"role": "user", "content": item["content"]}],
         "max_tokens": spec.max_tokens or item["max_tokens"], **specs.sampling(spec.sampling)}
    if b.get("temperature"):
        b["seed"] = item_seed(spec, item["id"])
    if spec.thinking in ("on", "off"):
        b["chat_template_kwargs"] = {"enable_thinking": spec.thinking == "on"}
    return {**b, **spec.extra}


def closed_loop(url: str, key: str | None, bodies: list[dict], n: int) -> list[dict]:
    """n streams; each sends the next queued request as soon as its last one ends."""
    t0, lock, nxt, recs = time.monotonic(), threading.Lock(), [0], [None] * len(bodies)

    def worker(stream: int) -> None:
        while True:
            with lock:
                k = nxt[0]
                nxt[0] += 1
            if k >= len(bodies):
                return
            recs[k] = {"index": k, "stream": stream, **client.stream(url, bodies[k], t0, key)}

    threads = [threading.Thread(target=worker, args=(s,), daemon=True) for s in range(n)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    return recs


def run_cell(args, spec: specs.Spec, model: str, tag: str, corpus: str, context: str, dispatch: str, cell: Path) -> dict:
    sampler = power.Sampler(spec.measure, getattr(args, "engine_pid", None))
    if dispatch.startswith("sessions:"):
        bench.flush(args.url, args.engine)
        with sampler:
            summary = {"cell": cell.name, "corpus": corpus, "context": context, "dispatch": dispatch,
                       **sessions.run_cell(args.url, model, spec, corpus, dispatch, cell, f"{tag}-{cell.name}",
                                           engine=args.engine)}
    else:
        n = specs.concurrency(dispatch)
        count = specs.requests(spec, corpus, n)
        items = corpora.items(corpus, context, count, f"{tag}-{cell.name}")
        bodies = [{**body(spec, model, it), **speculation.request_fields(args.engine)} for it in items]
        bench.flush(args.url, args.engine)
        before = speculation.snapshot(args.url, args.engine)
        with sampler:
            recs = closed_loop(args.url, args.api_key, bodies, n)
        after = speculation.snapshot(args.url, args.engine)
        with open(cell / "requests.jsonl", "w") as f:
            for it, b, r in zip(items, bodies, recs):
                fields = {k: v for k, v in b.items() if k != "messages"}
                f.write(json.dumps({"item": it["id"], "prompt_sha256": hashlib.sha256(it["content"].encode()).hexdigest(),
                                    "request": fields, **({"grade": it["grade"]} if "grade" in it else {}), **r}) + "\n")
        summary = {"cell": cell.name, "corpus": corpus, "context": context, "dispatch": dispatch,
                   **metrics.summarize(recs, n), "spec": speculation.cell(args.engine, before, after, recs)}
    if spec.measure:
        summary.update(sampler.summary(summary.get("output_tokens")))
    (cell / "cell.json").write_text(json.dumps(summary, indent=1) + "\n")
    return summary


def extra(args) -> dict | None:
    """--extra's fields, with --logprobs K's request fields (they change what the engine sends, so the spec hash)."""
    out = json.loads(args.extra) if args.extra else {}
    if args.logprobs:
        out.update(logprobs=True, top_logprobs=args.logprobs)
    return out or None


def served_model(url: str, key: str | None) -> str:
    models = bench.http(url + "/v1/models")
    return models["data"][0]["id"]


def run(args) -> int:
    spec = specs.build(args.preset, corpus=args.corpus, context=args.context, dispatch=args.dispatch,
                       sampling=args.sampling, seed=args.seed, thinking=args.thinking, max_tokens=args.max_tokens,
                       requests_per_stream=args.requests_per_stream, min_requests=args.min_requests,
                       requests=counts(args.requests) if args.requests else None,
                       extra=extra(args), duration=args.duration, tool_time=True if args.tool_time else None,
                       measure=args.measure)
    if args.engine not in bench.SUITE["engines"]:
        raise SystemExit(f"infer-bench: unknown engine {args.engine!r} (known: {', '.join(bench.SUITE['engines'])})")
    plan = cells(spec)
    out = Path(args.out)
    model = args.model or served_model(args.url, args.api_key)
    meta = {"version": specs.VERSION, "spec": spec.as_dict(), "spec_hash": spec.digest(), "engine": args.engine,
            "engine_version": args.engine_version, "model": model}
    path = out / "run.json"
    if path.exists():
        old = json.loads(path.read_text())
        diff = [k for k in ("spec_hash", "engine", "engine_version", "model") if old.get(k) != meta[k]]
        if diff:
            raise SystemExit(f"infer-bench: {out} holds another run ({', '.join(diff)} differ); use another --out")
        tag = old["tag"]
    else:
        out.mkdir(parents=True, exist_ok=True)
        tag = time.strftime("%Y%m%d%H%M%S")
        path.write_text(json.dumps({**meta, "tag": tag, "server": bench.describe(args.url, args.engine),
                                    "contract": check.cheap(args.url, args.engine, model, args.api_key),
                                    "evals_commit": suite.git("rev-parse", "HEAD") or suite.installed_commit(),
                                    "evals_tree": suite.evals_tree()}, indent=1) + "\n")
    client.stream(args.url, {"model": model, "messages": [{"role": "user", "content": WARMUP}], "max_tokens": 16},
                  time.monotonic(), args.api_key)
    print(f"infer-bench {spec.digest()}: {len(plan)} cells into {out}", flush=True)
    for corpus, context, dispatch in plan:
        cell = out / "cells" / cell_name(corpus, context, dispatch)
        if (cell / "cell.json").exists():
            continue
        cell.mkdir(parents=True, exist_ok=True)
        s = run_cell(args, spec, model, tag, corpus, context, dispatch, cell)
        print(row(s), flush=True)
    return 0


def load_cells(run_dir: Path) -> dict[str, dict]:
    return {p.parent.name: json.loads(p.read_text()) for p in sorted((run_dir / "cells").glob("*/cell.json"))}


def fmt(v, digits: int = 1) -> str:
    return "-" if v is None else f"{v:.{digits}f}"


HEADER = (f"{'cell':<28} {'N':>3} {'req':>4} {'steady t/s':>10} {'req t/s p50':>11} {'ttft p50':>8} {'ttft p99':>8} "
          f"{'tau':>5} {'cached':>6}  notes")


def row(s: dict, base: dict | None = None) -> str:
    tau = (s.get("spec") or {}).get("accept_length")
    notes = "; ".join(s.get("invalid") or [])
    if base and s.get("steady_tps") and base.get("steady_tps"):
        notes = (f"x{s['steady_tps'] / base['steady_tps']:.3f} vs base" + (f"; {notes}" if notes else ""))
    return (f"{s['cell']:<28} {s['concurrency']:>3} {s['requests']:>4} {fmt(s.get('steady_tps')):>10} "
            f"{fmt(s.get('per_request_tps_p50')):>11} {fmt(s.get('ttft_p50_s'), 3):>8} {fmt(s.get('ttft_p99_s'), 3):>8} "
            f"{fmt(tau, 2):>5} {fmt(100 * s['cached_share'] if s.get('cached_share') is not None else None, 0):>5}%  "
            f"{'INVALID: ' if s.get('invalid') else ''}{notes}")


def report(args) -> int:
    run_dir = Path(args.run)
    base = load_cells(Path(args.base)) if args.base else {}
    meta = json.loads((run_dir / "run.json").read_text())
    print(f"{run_dir}: {meta['engine']} {meta.get('engine_version') or ''} {meta['model']} {meta['spec_hash']}")
    print(HEADER)
    for name, s in load_cells(run_dir).items():
        print(row(s, base.get(name)))
    return 0


def grade_cmd(args) -> int:
    from evals.infer_bench import grade
    grades = grade.grade_run(Path(args.run), force=args.force)
    if not grades:
        print(f"{args.run}: no graded cells (graded corpora: {', '.join([*corpora.GRADED, 'ruler'])})")
    for name, g in grades.items():
        groups = "  ".join(f"{k} {v:.1f}" for k, v in g["by_group"].items())
        print(f"{name:<28} n={g['n']:<5} {g['mean']:6.2f}{'%' if g['kind'] == 'binary' else ''}  {groups}")
    return 0


def compare_cmd(args) -> int:
    from evals.infer_bench import grade
    r = grade.compare(Path(args.base), Path(args.cand))
    if args.json:
        Path(args.json).write_text(json.dumps(r, indent=1) + "\n")
    print(f"base {r['base']}\ncand {r['cand']}" + ("" if r["same_spec"] else "\n(different specs: speed only, no pairing)"))
    print(f"{'cell':<28} {'steady':>7} {'request':>7} {'tau base':>8} {'tau cand':>8}  quality (cand - base, points)")
    for c in r["cells"]:
        q = c.get("quality")
        qs = (f"{q['base'] * (100 if q['kind'] == 'binary' else 1):.1f} -> {q['cand'] * (100 if q['kind'] == 'binary' else 1):.1f}"
              f"  {q['delta']:+.2f} [{q['ci95'][0]:+.2f}, {q['ci95'][1]:+.2f}] p={q['p']:.3g}") if q else ""
        print(f"{c['cell']:<28} {fmt(c['steady_ratio'], 3):>7} {fmt(c['request_ratio'], 3):>7} {fmt(c['tau'][0], 2):>8} "
              f"{fmt(c['tau'][1], 2):>8}  {qs}{'  INVALID cell' if c['invalid'] else ''}")
    if p := r["pooled"]:
        half = (p["ci95"][1] - p["ci95"][0]) / 2
        print(f"pooled right/wrong: n={p['n']} {p['delta']:+.2f} points [{p['ci95'][0]:+.2f}, {p['ci95'][1]:+.2f}] "
              f"p={p['p']:.3g}; this run sees a loss of about {half:.1f} points")
    print(f"verdict: {r['verdict']}" + "".join(f"\n  {w}" for w in r["worse"]))
    return 0


def record_cmd(args) -> int:
    if args.action == "proxy":
        from evals import agent_traffic
        sys.argv = ["agent-traffic", "proxy", *args.rest]
        return agent_traffic.main()
    if not args.rest or "--out" not in args.rest:
        raise SystemExit("infer-bench record convert REC [REC ...] --out REPLAY")
    i = args.rest.index("--out")
    out, recs = Path(args.rest[i + 1]), [Path(x) for x in args.rest[:i] + args.rest[i + 2:]]
    r = sessions.convert(recs, out)
    print(f"{out}: {r['conversations']} conversations, {r['turns']} turns ({r['skipped']} requests skipped); "
          f"replay with --corpus recorded:{out} --dispatch sessions:S/N")
    return 0


def check_cmd(args) -> int:
    from evals import checks
    try:
        result = check.run(args.url, args.engine, args.model, args.api_key)
    except checks.CannotRun as exc:
        print(f"infer-bench check could not run: {exc}", file=sys.stderr)
        return 2
    print(f"{args.url}: {result['model']} as {args.engine}")
    print(check.table(result))
    if args.out:
        Path(args.out).write_text(json.dumps({"url": args.url, **result}, indent=1) + "\n")
    return 1 if any(f["status"] == "fail" for f in result["features"]) else 0


def l0_cmd(args) -> int:
    from evals.infer_bench import l0
    try:
        if args.runs:
            pairs = l0.from_runs(Path(args.runs[0]), Path(args.runs[1]))
        elif args.url and args.cand_url:
            models = (args.model or served_model(args.url, args.api_key),
                      args.cand_model or served_model(args.cand_url, args.api_key))
            pairs = l0.live(args.url, args.cand_url, args.top_logprobs, args.max_tokens, models, args.api_key)
        else:
            raise SystemExit("infer-bench l0: give --url BASE --cand-url CAND, or --runs BASE_RUN CAND_RUN")
    except l0.NotExposed as exc:
        print(f"L0 not exposed: {exc}")
        return 2
    result = l0.compare(pairs)
    print(l0.table(result))
    if args.json:
        Path(args.json).write_text(json.dumps(result, indent=1) + "\n")
    return 0


def list_(args) -> int:
    print("presets:")
    for name, p in specs.PRESETS.items():
        print(f"  {name:<10} " + "  ".join(f"{k}={','.join(v) if isinstance(v, tuple) else v}" for k, v in p.items()))
    print("corpora:")
    for name, (_, cap) in corpora.SHORT.items():
        print(f"  {name:<10} short prompts, output cap {cap}")
    for name in corpora.GRADED:
        print(f"  {name:<10} graded, sharar-eval run's prompts and caps")
    print(f"  {'ruler':<10} RULER v2 at {', '.join(corpora.RULER_CONTEXTS)}")
    print(f"  {'agent':<10} agentperf-local's recorded agent tasks, for sessions:S/N")
    print(f"  {'recorded:DIR':<10} a replay `infer-bench record convert` wrote, for sessions:S/N")
    print(f"  {'code-long':<10} CPython source at {', '.join(corpora.CONTEXTS)}, a walkthrough of up to "
          f"{corpora.WALKTHROUGH_TOKENS} tokens")
    return 0


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="sharar-eval infer-bench", description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="command", required=True)
    r = sub.add_parser("run", help="run a spec's cells into a run directory")
    r.add_argument("--url", required=True)
    r.add_argument("--out", required=True)
    r.add_argument("--preset", choices=list(specs.PRESETS))
    r.add_argument("--corpus", type=csv, help="comma-separated corpora (infer-bench list)")
    r.add_argument("--context", type=csv, help="comma-separated contexts for long corpora: 8k,16k,32k,64k,128k,256k")
    r.add_argument("--dispatch", type=csv, help="comma-separated closed:N (N in flight) or sessions:S/N (S open conversations)")
    r.add_argument("--sampling", help="greedy, or T,top_p,top_k (sampled requests carry a seed per item)")
    r.add_argument("--seed", type=int, help="another set of per-item seeds for a sampled run")
    r.add_argument("--thinking", choices=("on", "off", "server"), help="server: send nothing about thinking")
    r.add_argument("--max-tokens", type=int, help="replaces every corpus's output cap")
    r.add_argument("--requests-per-stream", type=int, help="a cell sends max(min-requests, N x this)")
    r.add_argument("--min-requests", type=int)
    r.add_argument("--requests", help="requests per cell: N for every corpus, or corpus=N,... (graded runs: one per item)")
    r.add_argument("--duration", type=int, help="sessions cells: seconds of turns (default 300)")
    r.add_argument("--tool-time", action="store_true", help="sessions cells: wait each turn's recorded tool time")
    r.add_argument("--extra", help="JSON object sent with every request, e.g. an engine's own fields")
    r.add_argument("--logprobs", type=int, metavar="K", help="log every token's top K logprobs (for infer-bench l0 --runs)")
    r.add_argument("--measure", type=csv, help="power,memory: sampled through each cell (nvidia-smi, tegrastats, powermetrics)")
    r.add_argument("--engine-pid", type=int, help="with --measure memory: also the engine process's resident memory")
    r.add_argument("--engine", default="openai", help="an engine of evals/workloads/bench_v1.json (flush, self-description)")
    r.add_argument("--engine-version", default="", help="the engine's version and configuration, recorded in run.json")
    r.add_argument("--model", help="served model name (default: the first of /v1/models)")
    r.add_argument("--api-key")
    r.set_defaults(fn=run)
    p = sub.add_parser("report", help="a run's cells; with a base run, the ratio of steady-state tok/s to it")
    p.add_argument("run")
    p.add_argument("base", nargs="?")
    p.set_defaults(fn=report)
    g = sub.add_parser("grade", help="score a run's graded requests from its log (no server needed)")
    g.add_argument("run")
    g.add_argument("--force", action="store_true", help="grade again cells already graded")
    g.set_defaults(fn=grade_cmd)
    c = sub.add_parser("compare", help="two runs of one spec: speed ratios, tau, paired quality and a verdict")
    c.add_argument("base")
    c.add_argument("cand")
    c.add_argument("--json", help="also write the comparison here")
    c.set_defaults(fn=compare_cmd)
    rc = sub.add_parser("record", help="proxy: record an agent's traffic (agent-traffic proxy); convert: recordings -> a replay")
    rc.add_argument("action", choices=("proxy", "convert"))
    rc.add_argument("rest", nargs=argparse.REMAINDER)
    rc.set_defaults(fn=record_cmd)
    k = sub.add_parser("check", help="the engine contract against a live server: feature, result, fallback")
    k.add_argument("--url", required=True)
    k.add_argument("--engine", default="openai", choices=list(bench.SUITE["engines"]))
    k.add_argument("--model")
    k.add_argument("--api-key")
    k.add_argument("--out", help="also write the result here as JSON")
    k.set_defaults(fn=check_cmd)
    z = sub.add_parser("l0", help="L0: KL and argmax agreement from top_logprobs, two servers or two runs")
    z.add_argument("--url", help="the base server")
    z.add_argument("--cand-url", help="the candidate server")
    z.add_argument("--runs", nargs=2, metavar=("BASE_RUN", "CAND_RUN"), help="two runs recorded with --logprobs K")
    z.add_argument("--top-logprobs", type=int, default=5)
    z.add_argument("--max-tokens", type=int, default=128)
    z.add_argument("--model")
    z.add_argument("--cand-model")
    z.add_argument("--api-key")
    z.add_argument("--json", help="also write the result here")
    z.set_defaults(fn=l0_cmd)
    sub.add_parser("list", help="presets and corpora").set_defaults(fn=list_)
    args = ap.parse_args(argv)
    return args.fn(args)


if __name__ == "__main__":
    sys.exit(main())
