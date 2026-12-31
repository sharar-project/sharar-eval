"""The infer-bench command (docs/infer-bench.md).

    sharar-eval infer-bench gather --url URL --out SET --each 3 --python PYTHON3.10
    sharar-eval infer-bench run rsi --set SET --url URL --engine hibana --engine-version V --engine-pid PID --out runs/ib/x
    sharar-eval infer-bench run fixed --batch 1,4 --context 8k,32k --set SET --url URL --out runs/ib/f
    sharar-eval infer-bench run full --set SET --url URL --out runs/ib/r
    sharar-eval infer-bench report runs/ib/x --reference runs/ib/ref --json x.json

A run directory holds one spec: run.json records it, its hash and what served it; loads/<name>/ holds requests.jsonl (every
request: its turn, timings, reply, usage) and point.json (the summary). A finished load is skipped on a rerun, so an
interrupted run resumes. The engine's prefix cache is flushed before each load where the engine registry
(evals/workloads/bench_v1.json) gives an endpoint. Every prompt opens with digits of its own: from the spec's hash where the
cache can be flushed, so that two runs send the same prompts, else from the clock, so that nothing is found cached.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from dataclasses import asdict
from pathlib import Path

from evals import bench, suite
from evals.infer_bench import client, gather, memory, replay, report
from evals.infer_bench import spec as specs


def numbers(text: str) -> tuple[int, ...]:
    """"1,4" or "8k,32k"."""
    try:
        out = tuple(int(x.strip().lower().removesuffix("k")) for x in text.split(","))
        assert out and min(out) > 0
        return out
    except (ValueError, AssertionError):
        raise argparse.ArgumentTypeError(f"{text!r} is not a list such as 1,4 or 8k,32k") from None


def sampling(text: str) -> tuple[float, float, int]:
    try:
        t, p, k = text.split(",")
        return float(t), float(p), int(k)
    except ValueError:
        raise argparse.ArgumentTypeError(f"{text!r} is not temperature,top_p,top_k") from None


def run(args) -> int:
    if args.config != "fixed" and (args.batch or args.context):
        raise SystemExit("infer-bench: --batch and --context belong to the fixed configuration")
    tasks = gather.load(Path(args.set).expanduser())
    spec = specs.Spec(args.config, gather.digest(Path(args.set).expanduser() / "sessions.jsonl"),
                      specs.loads(args.config, args.batch or (1, 4), args.context or (8,)),
                      specs.RSI_PAUSE_CAP if args.config == "rsi" else 300.0, args.seed, args.sampling, args.thinking,
                      json.loads(args.extra) if args.extra else {})
    for load in spec.loads:
        if load.sessions:
            replay.chosen(tasks, load, spec.seed)  # says before anything runs that the set has too few sessions for a load
    url, out = args.url.rstrip("/"), Path(args.out)
    model = args.model or bench.http(url + "/v1/models")["data"][0]["id"]
    meta = {"spec_hash": spec.digest(), "engine": args.engine, "engine_version": args.engine_version, "model": model}
    path = out / "run.json"
    if path.exists():
        old = json.loads(path.read_text())
        if diff := [k for k in meta if old[k] != meta[k]]:
            raise SystemExit(f"infer-bench: {out} holds another run ({', '.join(diff)} differ); use another --out")
        tag = old["tag"]
    else:
        out.mkdir(parents=True, exist_ok=True)
        tag = spec.digest() if bench.SUITE["engines"][args.engine].get("flush") else time.strftime("%Y%m%d%H%M%S")
        path.write_text(json.dumps({**meta, "spec": asdict(spec), "loads": [x.name for x in spec.loads], "set": str(args.set), "tag": tag,
                                    "server": bench.describe(url, args.engine), "evals_commit": suite.git("rev-parse", "HEAD") or suite.installed_commit(),
                                    "evals_tree": suite.evals_tree()}, indent=1) + "\n")
    hello = client.stream(url, {"model": model, "messages": [{"role": "user", "content": "Say hello in one short sentence."}], "max_tokens": 16},
                          time.monotonic(), args.api_key)
    if hello["error"]:
        raise SystemExit(f"infer-bench: {url} does not answer: {hello['error']}")
    print(f"infer-bench {args.config} {spec.digest()}: {len(spec.loads)} loads into {out}\n{report.HEADER}", flush=True)
    for load in spec.loads:
        d = out / "loads" / load.name
        if (d / "point.json").exists():
            continue
        d.mkdir(parents=True, exist_ok=True)
        bench.flush(url, args.engine)
        t0 = time.monotonic()
        with memory.Sampler(args.engine_pid) as held:
            point = replay.run(url, args.api_key, model, spec, load, tasks, d, f"{tag}-{load.name}", args.engine)
        point.update(memory_gib=held.gib, seconds=round(time.monotonic() - t0, 1))
        (d / "point.json").write_text(json.dumps(point, indent=1) + "\n")
        print(report.row({**point, "load": load.name}), flush=True)
    return 0


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="sharar-eval infer-bench", description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="command", required=True)
    r = sub.add_parser("run", help="send a configuration's loads into a run directory")
    r.add_argument("config", choices=("rsi", "fixed", "full"), help="rsi: a short realistic frontier; fixed: chosen batch sizes and context "
                   "lengths; full: the realistic frontier to 128 agents and nine diagnostic ones")
    r.add_argument("--set", required=True, help="a set `infer-bench gather` recorded")
    r.add_argument("--url", required=True)
    r.add_argument("--out", required=True)
    r.add_argument("--batch", type=numbers, help="fixed: requests in flight, e.g. 1,4,16 (default 1,4)")
    r.add_argument("--context", type=numbers, help="fixed: prompt lengths, e.g. 8k,32k (default 8k)")
    r.add_argument("--engine", default="openai", choices=list(bench.SUITE["engines"]), help="how to flush its cache and read its counters")
    r.add_argument("--engine-version", default="", help="the engine's version and configuration, recorded in run.json")
    r.add_argument("--engine-pid", type=int, help="the server's top process, whose host memory counts too")
    r.add_argument("--sampling", type=sampling, default=(1.0, 0.95, 20), help="temperature,top_p,top_k (default 1.0,0.95,20)")
    r.add_argument("--thinking", choices=("on", "off", "server"), default="on", help="server: send nothing about it (default %(default)s)")
    r.add_argument("--extra", help="JSON object sent with every request, e.g. a reasoning_effort")
    r.add_argument("--seed", type=int, default=0, help="other turns and other sampling seeds")
    r.add_argument("--model", help="served model name (default: the first of /v1/models)")
    r.add_argument("--api-key")
    r.set_defaults(fn=run)
    report.add_parser(sub)
    gather.add_parser(sub)
    args = ap.parse_args(argv)
    return args.fn(args)


if __name__ == "__main__":
    sys.exit(main())
