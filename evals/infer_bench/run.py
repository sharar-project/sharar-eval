"""The infer-bench command: run a spec's cells into one run directory, list presets, report runs.

    sharar-eval infer-bench run --url URL --preset smoke --out runs/ib/x
    sharar-eval infer-bench run --url URL --preset speed --corpus code,ruler --context 32k --dispatch closed:1,closed:8 \
        --sampling 1.0,0.95,20 --thinking on --engine hibana --engine-version "main@abc1234 fast" --out runs/ib/x
    sharar-eval infer-bench report runs/ib/x [runs/ib/base]
    sharar-eval infer-bench list

A run directory holds one spec (run.json records it and its hash; a later run into it must have the same hash) and per
cell `cells/<corpus>-<context>-<dispatch>/`: requests.jsonl (the log: per request the item id, the prompt's sha256,
the request fields but the messages, the stream's timings, the reply, usage and finish reason) and cell.json (the
summary). A finished cell is skipped on a rerun, so an interrupted run resumes. Before each cell the engine's prefix
cache is flushed where the engine registry (evals/workloads/bench_v1.json) gives an endpoint; every request opens
with its own tag either way. Speculation counters (Hibana's /get_server_info spec_stats) are read before and after
each cell: accept_length is the mean tokens a request emits per verify round over the cell (tau).
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
import threading
import time
from pathlib import Path

from evals import bench, efficiency, suite
from evals.infer_bench import client, corpora, metrics
from evals.infer_bench import spec as specs

WARMUP = "Say hello in one short sentence."


def csv(text: str) -> tuple[str, ...]:
    return tuple(x.strip() for x in text.split(",") if x.strip())


def cells(spec: specs.Spec) -> list[tuple[str, str, str]]:
    out = []
    for corpus in spec.corpus:
        if not corpora.known(corpus):
            raise SystemExit(f"infer-bench: unknown corpus {corpus!r} (known: {', '.join([*corpora.SHORT, *corpora.LONG])})")
        for context in corpora.contexts(corpus, spec.context):
            out += [(corpus, context, d) for d in spec.dispatch]
    return out


def cell_name(corpus: str, context: str, dispatch: str) -> str:
    return f"{corpus}-{context}-{dispatch.replace(':', '')}"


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
    n = specs.concurrency(dispatch)
    count = max(spec.min_requests, n * spec.requests_per_stream)
    items = corpora.items(corpus, context, count, f"{tag}-{cell.name}")
    bodies = [body(spec, model, it) for it in items]
    bench.flush(args.url, args.engine)
    before = efficiency.spec_counters(args.url)
    recs = closed_loop(args.url, args.api_key, bodies, n)
    after = efficiency.spec_counters(args.url)
    with open(cell / "requests.jsonl", "w") as f:
        for it, b, r in zip(items, bodies, recs):
            fields = {k: v for k, v in b.items() if k != "messages"}
            f.write(json.dumps({"item": it["id"], "prompt_sha256": hashlib.sha256(it["content"].encode()).hexdigest(),
                                "request": fields, **({"grade": it["grade"]} if "grade" in it else {}), **r}) + "\n")
    summary = {"cell": cell.name, "corpus": corpus, "context": context, "dispatch": dispatch,
               **metrics.summarize(recs, n), "spec": efficiency.spec_delta(before, after)}
    (cell / "cell.json").write_text(json.dumps(summary, indent=1) + "\n")
    return summary


def served_model(url: str, key: str | None) -> str:
    models = bench.http(url + "/v1/models")
    return models["data"][0]["id"]


def run(args) -> int:
    spec = specs.build(args.preset, corpus=args.corpus, context=args.context, dispatch=args.dispatch,
                       sampling=args.sampling, seed=args.seed, thinking=args.thinking, max_tokens=args.max_tokens,
                       requests_per_stream=args.requests_per_stream, min_requests=args.min_requests,
                       extra=json.loads(args.extra) if args.extra else None)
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


def list_(args) -> int:
    print("presets:")
    for name, p in specs.PRESETS.items():
        print(f"  {name:<10} " + "  ".join(f"{k}={','.join(v) if isinstance(v, tuple) else v}" for k, v in p.items()))
    print("corpora:")
    for name, (_, cap) in corpora.SHORT.items():
        print(f"  {name:<10} short prompts, output cap {cap}")
    print(f"  {'ruler':<10} RULER v2 at {', '.join(corpora.RULER_CONTEXTS)}")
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
    r.add_argument("--dispatch", type=csv, help="comma-separated closed:N")
    r.add_argument("--sampling", help="greedy, or T,top_p,top_k (sampled requests carry a seed per item)")
    r.add_argument("--seed", type=int, help="another set of per-item seeds for a sampled run")
    r.add_argument("--thinking", choices=("on", "off", "server"), help="server: send nothing about thinking")
    r.add_argument("--max-tokens", type=int, help="replaces every corpus's output cap")
    r.add_argument("--requests-per-stream", type=int, help="a cell sends max(min-requests, N x this)")
    r.add_argument("--min-requests", type=int)
    r.add_argument("--extra", help="JSON object sent with every request, e.g. an engine's own fields")
    r.add_argument("--engine", default="openai", help="an engine of evals/workloads/bench_v1.json (flush, self-description)")
    r.add_argument("--engine-version", default="", help="the engine's version and configuration, recorded in run.json")
    r.add_argument("--model", help="served model name (default: the first of /v1/models)")
    r.add_argument("--api-key")
    r.set_defaults(fn=run)
    p = sub.add_parser("report", help="a run's cells; with a base run, the ratio of steady-state tok/s to it")
    p.add_argument("run")
    p.add_argument("base", nargs="?")
    p.set_defaults(fn=report)
    sub.add_parser("list", help="presets and corpora").set_defaults(fn=list_)
    args = ap.parse_args(argv)
    return args.fn(args)


if __name__ == "__main__":
    sys.exit(main())
