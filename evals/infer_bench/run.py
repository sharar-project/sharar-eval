"""The infer-bench command: run a spec's cells into one run directory, list presets, report runs.

    sharar-eval infer-bench run --url URL --preset smoke --out runs/ib/x
    sharar-eval infer-bench run --url URL --preset speed --corpus code,ruler --context 32k --dispatch closed:1,closed:8 \
        --sampling 1.0,0.95,20 --thinking on --engine hibana --engine-version "main@abc1234 fast" --out runs/ib/x
    sharar-eval infer-bench report runs/ib/x [runs/ib/base]
    sharar-eval infer-bench run --url URL --size quick --out runs/ib/x            # speed table and load sweep
    sharar-eval infer-bench perf runs/ib/x --reference runs/ib/ref                # and the frontier against a reference
    sharar-eval infer-bench run --url URL --preset L1 --out runs/ib/l1-cand      # graded corpora, every item once
    sharar-eval infer-bench grade runs/ib/l1-cand                                 # after the run, no server needed
    sharar-eval infer-bench compare runs/ib/l1-base runs/ib/l1-cand               # paired, with a verdict and its power
    sharar-eval infer-bench run --url URL --corpus math500,mmlupro,toolcall --requests 200 --out runs/ib/hard
    sharar-eval infer-bench run --url URL --corpus mrcr,longproc --context 32k,128k,out2k --out runs/ib/long
    sharar-eval infer-bench run --url URL --preset standard --out runs/ib/std     # the headline cells
    sharar-eval infer-bench scorecard runs/ib/std --gate runs/ib/gate.json        # each cell with its accuracy badge
    sharar-eval infer-bench run --url URL --preset rsi --out runs/ib/rsi          # the headline cells, hidden split
    sharar-eval infer-bench rsi runs/ib/rsi --gate runs/ib/gate.json [--baseline runs/ib/rsi-main]
    sharar-eval infer-bench record convert REC [REC ...] --out REPLAY             # OpenAI or Anthropic traffic
    sharar-eval infer-bench run --url URL --preset scheduler --dispatch poisson:2,poisson:8/32 --out runs/ib/x
    sharar-eval infer-bench run --url URL --preset speed --sampling model-card --generation-config Org/Model@COMMIT ...
    sharar-eval infer-bench run --url URL --preset speed --reference runs/ib/main --out runs/ib/x   # guard vs main
    sharar-eval infer-bench report runs/ib/x --reference runs/ib/main             # the reference checks, after the fact
    sharar-eval infer-bench run --url URL --preset cache --cache-tokens 600000 --out runs/ib/cache  # sessions:Fx/N
    sharar-eval infer-bench run --url URL --preset pressure --out runs/ib/p && sharar-eval infer-bench pressure runs/ib/p
    sharar-eval infer-bench run --url URL --preset smoke --measure power,memory --engine-pid PID --out runs/ib/x
    sharar-eval infer-bench check --url URL --engine sglang                       # the engine contract, before a run
    sharar-eval infer-bench l0 --url BASE --cand-url CAND                         # KL and argmax agreement, per domain
    sharar-eval infer-bench run --url URL --preset L1 --engine-version main@abc --save-baseline --out runs/ib/l1-base
    sharar-eval infer-bench compare runs/ib/l1-cand                               # the base found by its spec hash
    sharar-eval infer-bench gate --url URL --candidate-url URL2 --base-version main@abc --method kv-cache \
        --level auto --out runs/ib/gate-x                                         # lossless, passed@Lk or rejected
    sharar-eval infer-bench list                                                  # presets with their power, corpora

A run directory holds one spec (run.json records it and its hash; a later run into it must have the same hash) and per
cell `cells/<corpus>-<context>-<dispatch>/`: requests.jsonl (the log: per request the item id, the prompt's sha256,
the request fields but the messages, the stream's timings, the reply, usage and finish reason) and cell.json (the
summary). A finished cell is skipped on a rerun, so an interrupted run resumes. Before each cell the engine's prefix
cache is flushed where the engine registry (evals/workloads/bench_v1.json) gives an endpoint; every request opens
with its own tag either way. With a flush endpoint the tags come from the spec's hash, so two runs of one spec send the
same prompts and pair without the noise a changed tag adds; without one they come from the clock, so that a second run on
a server finds nothing cached (--tag T gives two servers the same prompts). Speculation counters are read per --engine (evals/infer_bench/speculation.py: Hibana,
vLLM server-wide around each cell; SGLang, llama.cpp per request): accept_length is the mean tokens a request emits
per verify round over the cell (tau), None where the engine does not expose it. run.json carries the cheap subset of
`check` (contract), and with --measure each cell its power, energy, tok/J and peak memory (power.py). Thinking is each
corpus's own (on for math500, off for the rest) unless --thinking sets it for all, and a variant corpus fixes its thinking and
sampling (graded.VARIANTS); cell.json records the cell's.

`--split hidden` sends only the keyed held-out share of every corpus and needs the key; `public` (the default) leaves
that share out, given the key or the membership file `infer-bench hidden-ids` writes with it (evals/infer_bench/hidden.py). `scorecard` and `rsi` read the headline cells
(evals/infer_bench/scorecard.py).

Dispatch: closed:N here, agents:N/T in agents.py, poisson:RATE[/MAX] in openloop.py, sessions:S/N and sessions:Fx/N in sessions.py. With
--reference the guard also checks each cell against the same cell of a run of the same spec (reference.py).
`--sampling model-card` resolves the checkpoint's generation config into the spec (modelcard.py).
"""
from __future__ import annotations

import argparse
import dataclasses
import hashlib
import json
import sys
import threading
import time
from pathlib import Path

from evals import bench, suite
from evals.infer_bench import agents, check, client, copying, corpora, metrics, openloop, power, reference, sessions, speculation
from evals.infer_bench import spec as specs

WARMUP = "Say hello in one short sentence."


def csv(text: str) -> tuple[str, ...]:
    return tuple(x.strip() for x in text.split(",") if x.strip())


def counts(text: str) -> dict:
    """"300" (every corpus) or "gsm8k=300,ruler=24"; "all" is every item of a cell's pool once."""
    if text.isdigit() or text == "all":
        return {"*": int(text) if text.isdigit() else text}
    return {k: v if v == "all" else int(v) for k, v in (x.split("=") for x in csv(text))}


def cells(spec: specs.Spec) -> list[tuple[str, str, str]]:
    if spec.cells:
        out = [tuple(c.split()) for c in spec.cells]
        for corpus, context, _ in out:
            if not sessions.is_session_corpus(corpus) and context not in corpora.contexts(corpus, (context,)):
                raise SystemExit(f"infer-bench: corpus {corpus!r} has no context {context!r}")
        return out
    out = []
    for corpus in spec.corpus:
        if sessions.is_session_corpus(corpus):
            out += [(corpus, "replay", d) for d in spec.dispatch if d.startswith(("sessions:", "agents:"))]
            continue
        if not corpora.known(corpus):
            raise SystemExit(f"infer-bench: unknown corpus {corpus!r} (known: {', '.join([*corpora.SHORT, *corpora.GRADED, *corpora.LONG])})")
        for context in corpora.contexts(corpus, spec.context):
            out += [(corpus, context, d) for d in spec.dispatch if not d.startswith(("sessions:", "agents:"))]
    if not out:
        raise SystemExit("infer-bench: no cells: sessions and agents dispatch take the agent corpora (agent, recorded:<dir>), "
                         "closed:N the others")
    return out


def cell_name(corpus: str, context: str, dispatch: str) -> str:
    if corpus.startswith(("recorded:", "traces:")):
        kind, path = corpus.split(":", 1)
        corpus = f"{kind}-{Path(path).name}"
    return f"{corpus}-{context}-{dispatch.replace(':', '').replace('/', 'x')}"


def item_seed(spec: specs.Spec, item_id: str) -> int:
    """The same item gets the same seed in every run of a spec's seed, so sampled runs pair by item."""
    return int.from_bytes(hashlib.sha256(f"{spec.seed}:{item_id}".encode()).digest()[:4], "big")


def body(spec: specs.Spec, model: str, item: dict, thinking: str | None = None) -> dict:
    """thinking: the cell's (corpora.thinking); by default the spec's, else off."""
    thinking = thinking or spec.thinking or "off"
    b = {"model": model, "messages": item.get("messages") or [{"role": "user", "content": item["content"]}],
         "max_tokens": spec.max_tokens or item["max_tokens"], **specs.sampling(spec.sampling)}
    if item.get("tools"):
        b["tools"] = item["tools"]
    if b.get("temperature"):
        b["seed"] = item_seed(spec, item["id"])
    if thinking in ("on", "off"):
        b["chat_template_kwargs"] = {"enable_thinking": thinking == "on"}
    return {**b, **spec.extra}


def prompt_sha256(item: dict, body: dict) -> str:
    prompt = item["content"] if "content" in item else json.dumps([body["messages"], body.get("tools")], sort_keys=True)
    return hashlib.sha256(prompt.encode()).hexdigest()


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
    spec = specs.for_corpus(spec, corpus)
    thinking = corpora.thinking(corpus, spec.thinking)
    sampler = power.Sampler(spec.measure, getattr(args, "engine_pid", None))
    began = time.time()
    if dispatch.startswith("sessions:"):
        bench.flush(args.url, args.engine)
        with sampler:
            summary = {"cell": cell.name, "corpus": corpus, "context": context, "dispatch": dispatch, "thinking": thinking,
                       **sessions.run_cell(args.url, model, dataclasses.replace(spec, thinking=thinking), corpus,
                                           dispatch, cell, f"{tag}-{cell.name}", getattr(args, "cache_tokens", None),
                                           engine=args.engine)}
    elif dispatch.startswith("agents:"):
        bench.flush(args.url, args.engine)
        with sampler:
            summary = {"cell": cell.name, "corpus": corpus, "context": context, "dispatch": dispatch, "thinking": thinking,
                       **agents.run_cell(args.url, args.api_key, model, spec, corpus, dispatch, cell, f"{tag}-{cell.name}",
                                         thinking, args.engine)}
    else:
        if dispatch.startswith("poisson:"):
            rate, cap = specs.poisson(dispatch)
            count = openloop.requests(spec, corpus, rate)
        else:
            n = specs.concurrency(dispatch)
            count = specs.requests(spec, corpus, n)
        items = corpora.items(corpus, context, count, f"{tag}-{cell.name}", spec.split)
        bodies = [{**body(spec, model, it, thinking), **speculation.request_fields(args.engine)} for it in items]
        bench.flush(args.url, args.engine)
        before = speculation.snapshot(args.url, args.engine)
        with sampler:
            if dispatch.startswith("poisson:"):  # the schedule is seeded by the spec and the cell, not the run's tag
                recs = openloop.send(args.url, args.api_key, bodies,
                                     openloop.schedule(rate, count, f"{spec.seed}:{cell.name}"), cap)
            else:
                recs = closed_loop(args.url, args.api_key, bodies, n)
        after = speculation.snapshot(args.url, args.engine)
        found = copying.streamed(recs)
        logged = [{"item": it["id"], "prompt_sha256": prompt_sha256(it, b),
                   "request": {k: v for k, v in b.items() if k not in ("messages", "tools")},
                   **({"grade": it["grade"]} if "grade" in it else {}),
                   **({"repetitive_ratio": it["repetitive_ratio"]} if "repetitive_ratio" in it else {}), **r}
                  for it, b, r in zip(items, bodies, recs)]
        with open(cell / "requests.jsonl", "w") as f:
            f.writelines(json.dumps(r) + "\n" for r in logged)
        summary = {"cell": cell.name, "corpus": corpus, "context": context, "dispatch": dispatch, "thinking": thinking,
                   "sampling": spec.sampling, **(openloop.summarize(logged, rate, cap) if dispatch.startswith("poisson:") else metrics.summarize(logged, n)),
                   "spec": speculation.cell(args.engine, before, after, recs)}
        if found:
            why = copying.merged(recs, summary["spec"])
            summary.update({"copying": None, "copying_missing": why} if why else {"copying": copying.split(found, None)})
        if getattr(args, "reference", None):
            summary = reference.apply(summary, logged, Path(args.reference))
    if traces := getattr(args, "engine_traces", None):
        time.sleep(1)  # the engine writes them behind its replies
        found = copying.traced(Path(traces), began, time.time())
        summary["copying"] = copying.split(found, copying.think_end(args.url) if thinking == "on" else None)
    if spec.measure:
        summary.update(sampler.summary(summary.get("output_tokens")))
    (cell / "cell.json").write_text(json.dumps(summary, indent=1) + "\n")
    return summary


def extra(args) -> dict | None:
    """--extra's fields, with --logprobs K's and --token-ids' request fields (they change what the engine sends, so the spec hash)."""
    out = json.loads(args.extra) if args.extra else {}
    if args.logprobs:
        out.update(logprobs=True, top_logprobs=args.logprobs)
    if args.token_ids:
        out.update(return_token_ids=True)
    return out or None


def served_model(url: str, key: str | None) -> str:
    models = bench.http(url + "/v1/models")
    return models["data"][0]["id"]


def run(args) -> int:
    if args.engine not in bench.SUITE["engines"]:
        raise SystemExit(f"infer-bench: unknown engine {args.engine!r} (known: {', '.join(bench.SUITE['engines'])})")
    info = bench.describe(args.url, args.engine)
    card = None
    if args.sampling == "model-card":
        from evals.infer_bench import modelcard
        card = modelcard.resolve(args.generation_config, info)
    args.cache_tokens = args.cache_tokens or sessions.capacity(info)
    spec = specs.build(args.preset, args.size, corpus=args.corpus, context=args.context, dispatch=args.dispatch,
                       sampling=card["sampling"] if card else args.sampling, seed=args.seed, thinking=args.thinking,
                       max_tokens=args.max_tokens,
                       requests_per_stream=args.requests_per_stream, min_requests=args.min_requests,
                       requests=counts(args.requests) if args.requests else None,
                       extra=extra(args), duration=args.duration, tool_time=True if args.tool_time else None,
                       split=args.split, measure=args.measure)
    plan = cells(spec)
    if not args.cache_tokens and any(d.startswith("sessions:") and isinstance(sessions.parse(d)[0], float) for _, _, d in plan):
        raise SystemExit("infer-bench: sessions:Fx/N needs the KV capacity: give --cache-tokens N (the engine does not "
                         "report it)")
    if args.reference and json.loads((Path(args.reference) / "run.json").read_text())["spec_hash"] != spec.digest():
        raise SystemExit(f"infer-bench: the reference {args.reference} is another spec, not {spec.digest()}")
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
        flushes = bench.SUITE["engines"][args.engine].get("flush")
        tag = args.tag or (spec.digest().removeprefix("sha256:") if flushes else time.strftime("%Y%m%d%H%M%S"))
        path.write_text(json.dumps({**meta, "tag": tag, "server": info, **({"generation_config": card} if card else {}),
                                    "contract": check.cheap(args.url, args.engine, model, args.api_key),
                                    "evals_commit": suite.git("rev-parse", "HEAD") or suite.installed_commit(),
                                    "evals_tree": suite.evals_tree()}, indent=1) + "\n")
    client.stream(args.url, {"model": model, "messages": [{"role": "user", "content": WARMUP}], "max_tokens": 16},
                  time.monotonic(), args.api_key)
    print(f"infer-bench {spec.digest()}: {len(plan)} cells into {out}", flush=True)
    if spec.split == "public" and not spec.split_key:
        print("infer-bench: no hidden key or hidden-ids file set, so the public split sends every item, the hidden "
              "share included", flush=True)
    for corpus, context, dispatch in plan:
        cell = out / "cells" / cell_name(corpus, context, dispatch)
        if (cell / "cell.json").exists():
            continue
        cell.mkdir(parents=True, exist_ok=True)
        s = run_cell(args, spec, model, tag, corpus, context, dispatch, cell)
        print(row(s), flush=True)
    # what the engine says of itself once more: a run whose settings changed on the way is not one configuration's
    done = json.loads(path.read_text())
    path.write_text(json.dumps({**done, "server_after": bench.describe(args.url, args.engine)}, indent=1) + "\n")
    if args.save_baseline:
        from evals.infer_bench import baselines
        print(f"baseline stored at {baselines.save(store(args), out)}")
    return 0


def store(args) -> Path:
    from evals.infer_bench import baselines
    return Path(args.baselines) if args.baselines else baselines.default_store()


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


def turns_line(s: dict) -> str | None:
    """A sessions cell's cache report in one line: recompute, then TTFT p50/p99 by turn-index bucket."""
    if "by_turn" not in s:
        return None
    sized = s.get("sized")
    head = (f"    S={s['sessions']}" + (f" ({sized['factor']:g}x {sized['cache_tokens']} tokens / {sized['mean_open_context']:.0f})"
                                       if sized else "") + "  recomputed "
            + (f"{s['recomputed_tokens']} of {s['reusable_tokens']} reusable" if s.get("recomputed_tokens") is not None
               else "not exposed"))
    return head + "  ttft p50/p99 by turn: " + "  ".join(f"{k} {fmt(v['ttft_p50_s'], 3)}/{fmt(v['ttft_p99_s'], 3)}"
                                                  for k, v in s["by_turn"].items())


def report(args) -> int:
    run_dir = Path(args.run)
    base = load_cells(Path(args.base)) if args.base else {}
    meta = json.loads((run_dir / "run.json").read_text())
    if args.reference:
        reference.same_spec(run_dir, Path(args.reference))
    print(f"{run_dir}: {meta['engine']} {meta.get('engine_version') or ''} {meta['model']} {meta['spec_hash']}")
    print(HEADER)
    for name, s in load_cells(run_dir).items():
        if args.reference and (run_dir / "cells" / name / "requests.jsonl").exists():
            s = reference.apply(s, reference.log(run_dir / "cells" / name), Path(args.reference))
        print(row(s, base.get(name)))
        if s.get("rate"):
            print(f"    poisson {s['rate']:g}/s achieved {fmt(s.get('achieved_rate'), 2)}/s, {s['late']} late, "
                  f"e2e p50 {fmt(s.get('e2e_p50_s'), 3)} p99 {fmt(s.get('e2e_p99_s'), 3)} s, peak {s['concurrency']} in flight")
        if line := turns_line(s):
            print(line)
    return 0


def grade_cmd(args) -> int:
    from evals.infer_bench import grade
    grades = grade.grade_run(Path(args.run), force=args.force)
    if not grades:
        print(f"{args.run}: no graded cells (graded corpora: {', '.join([*corpora.GRADED, 'ruler', 'mrcr', 'longproc'])})")
    for name, g in grades.items():
        groups = "  ".join(f"{k} {v:.1f}" for k, v in g["by_group"].items())
        print(f"{name:<28} n={g['n']:<5} {g['mean']:6.2f}{'%' if g['kind'] == 'binary' else ''}  {groups}")
    return 0


def compare_cmd(args) -> int:
    from evals.infer_bench import grade
    if args.cand is None:
        from evals.infer_bench import baselines
        args.cand, args.base = args.base, baselines.base_for(store(args), Path(args.base), args.base_version)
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
    if any(c.get("same_prompts") is False for c in r["cells"]):
        print("the runs sent different prompts (their tags differ): more noise in every pair")
    if any(c.get("length") for c in r["cells"]):
        from evals.infer_bench import length
        print(f"{'output length':<28} {'tokens':>15} {'of them thinking':>17} {'capped':>9}  cand / base")
        for c in (c for c in r["cells"] if c.get("length")):
            x = c["length"]
            print(f"{c['cell']:<28} {x['base']:>6.0f} -> {x['cand']:<5.0f} {x['thinking'][0]:>8.0f} -> {x['thinking'][1]:<5.0f} "
                  f"{x['capped'][0]:>3} -> {x['capped'][1]:<3} {length.text(x)}{'  LONGER' if length.longer(x) else ''}")
        if r["length"]:
            print(f"output length over the {r['length']['cells']} right/wrong cells: {length.text(r['length'])}")
    if p := r["pooled"]:
        half = (p["ci95"][1] - p["ci95"][0]) / 2
        print(f"pooled right/wrong: n={p['n']} {p['delta']:+.2f} points [{p['ci95'][0]:+.2f}, {p['ci95'][1]:+.2f}] "
              f"p={p['p']:.3g}; this run sees a loss of about {half:.1f} points")
        print(f"power: {100 * p['discordant']:.1f}% of {p['n']} answers changed, so this run detects a loss of "
              f"2.8 x sqrt(d/n) = {fmt(p['detectable'], 2)} points 80% of the time")
    print(f"verdict: {r['verdict']}" + "".join(f"\n  {w}" for w in r["worse"]))
    return 0


def scorecard_cmd(args) -> int:
    from evals.infer_bench import scorecard
    gate, _ = scorecard.load_gate(args.gate)
    card = scorecard.scorecard(Path(args.run), gate)
    if args.json:
        Path(args.json).write_text(json.dumps(card, indent=1) + "\n")
    print(scorecard.render(card))
    return 0


def rsi_cmd(args) -> int:
    from evals.infer_bench import scorecard
    gate, gate_path = scorecard.load_gate(args.gate)
    r = scorecard.rsi(Path(args.run), gate, gate_path, Path(args.baseline) if args.baseline else None)
    Path(args.out or Path(args.run) / "rsi.json").write_text(json.dumps(r, indent=1) + "\n")
    print(json.dumps(r, indent=1))
    return 0


def pressure_cmd(args) -> int:
    from evals.infer_bench import pressure
    r = pressure.pressure(Path(args.run), Path(args.loaded) if args.loaded else None)
    if args.json:
        Path(args.json).write_text(json.dumps(r, indent=1) + "\n")
    print(f"unloaded {r['run']}\nloaded   {r['loaded_run']}")
    for p in r["pairs"]:
        q = p["quality"]
        scale = 100 if q["kind"] == "binary" else 1
        print(f"{p['loaded']:<28} vs {p['unloaded']:<28} n={q['n']:<5} {q['base'] * scale:.1f} -> {q['cand'] * scale:.1f}  "
              f"{q['delta']:+.2f} [{q['ci95'][0]:+.2f}, {q['ci95'][1]:+.2f}] p={q['p']:.3g}")
    if p := r["pooled"]:
        print(f"pooled right/wrong: n={p['n']} {p['delta']:+.2f} points [{p['ci95'][0]:+.2f}, {p['ci95'][1]:+.2f}] "
              f"p={p['p']:.3g}; this run sees a loss of about {(p['ci95'][1] - p['ci95'][0]) / 2:.1f} points")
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
    from evals.infer_bench import grade, graded
    print("presets:")
    for name, p in specs.PRESETS.items():
        print(f"  {name:<10} " + "  ".join(f"{k}={','.join(v) if isinstance(v, tuple) else v}" for k, v in p.items()))
        if (power := grade.stated_power(p)) and power["n"]:
            print(f"  {'':<10} power at 5% of answers changed: a pooled loss of {power['detectable']:.1f} points over "
                  f"{power['n']} right/wrong items is detected 80% of the time; "
                  + ", ".join(f"{c} {v:.1f}" for c, v in power["by_corpus"].items())
                  + (f"; data not here: {', '.join(power['missing'])}" if power["missing"] else ""))
    print("sizes:")
    for name, p in specs.SIZES.items():
        print(f"  {name:<10} " + ", ".join(p["cells"]))
    print("corpora:")
    for name, (_, cap) in corpora.SHORT.items():
        print(f"  {name:<10} short prompts, output cap {cap}")
    for name in corpora.GRADED:
        print(f"  {name:<10} {graded.ABOUT.get(name, 'graded, as sharar-eval run')}; thinking "
              + ("on in every run" if name in graded.VARIANTS else f"{graded.THINKING.get(name, 'off')} unless --thinking"))
    print(f"  {'ruler':<10} RULER v2 at {', '.join(corpora.RULER_CONTEXTS)}")
    print(f"  {'ruler-basic':<10} RULER v2's two basic needle tasks, also at {', '.join(corpora.BASIC_CONTEXTS)}")
    print(f"  {'agent':<10} agentperf-local's recorded agent tasks, for sessions:S/N or sessions:Fx/N")
    print(f"  {'claude-code':<10} 64 long Claude Code sessions (Open-SWE-Traces), for agents:N/T")
    print(f"  {'traces:SET':<10} sessions `infer-bench gather` made with a model, for agents:N/T; SET@new@1k-8k takes a kind and lengths of it")
    print(f"  {'recorded:DIR':<10} a replay `infer-bench record convert` wrote, for sessions:S/N or sessions:Fx/N")
    print(f"  {'code-long':<10} CPython source at {', '.join(corpora.CONTEXTS)}, a walkthrough of up to "
          f"{corpora.WALKTHROUGH_TOKENS} tokens")
    print(f"  {'mrcr':<10} graded, OpenAI MRCR conversations (2, 4, 8 needles) at {', '.join(corpora.CONTEXTS)}")
    print(f"  {'longproc':<10} graded, LongProc html_to_tsv, path_traversal, tom_tracking at output levels "
          f"out0.5k, out2k, out8k")
    return 0


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="sharar-eval infer-bench", description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="command", required=True)
    r = sub.add_parser("run", help="run a spec's cells into a run directory")
    r.add_argument("--url", required=True)
    r.add_argument("--out", required=True)
    what = r.add_mutually_exclusive_group()
    what.add_argument("--size", choices=list(specs.SIZES), help="the performance part: the speed table and the load sweep, "
                      "for `infer-bench perf`")
    what.add_argument("--preset", choices=list(specs.PRESETS))
    r.add_argument("--corpus", type=csv, help="comma-separated corpora (infer-bench list)")
    r.add_argument("--context", type=csv, help="comma-separated contexts for long corpora: 8k,16k,32k,64k,128k,256k; "
                   "longproc: out0.5k,out2k,out8k (all three when none is given)")
    r.add_argument("--dispatch", type=csv, help="comma-separated closed:N (N in flight), poisson:RATE[/MAX] (requests a "
                   "second, at most MAX in flight), sessions:S/N (S open conversations), sessions:Fx/N (F x the cache) or "
                   "agents:N/T (N agents at work, T scored turns each; N/Tp: with their pauses), agents:N/Kq (K fixed turns of every session)")
    r.add_argument("--sampling", help="greedy, model-card (the checkpoint's generation config) or T,top_p,top_k "
                   "(sampled requests carry a seed per item)")
    r.add_argument("--generation-config", help="model-card's source: a generation_config.json, a checkpoint directory "
                   "or REPO@COMMIT (default: the checkpoint the engine reports)")
    r.add_argument("--reference", help="a run of the same spec (main's): flag replies far shorter or longer, tau far above")
    r.add_argument("--cache-tokens", type=int, help="the engine's KV capacity in tokens for sessions:Fx/N "
                   "(default: what the engine reports)")
    r.add_argument("--seed", type=int, help="another set of per-item seeds for a sampled run")
    r.add_argument("--thinking", choices=("on", "off", "server"),
                   help="every corpus (default: each corpus's own, on for math500, off for the rest); server: send nothing")
    r.add_argument("--max-tokens", type=int, help="replaces every corpus's output cap")
    r.add_argument("--requests-per-stream", type=int, help="a cell sends max(min-requests, N x this)")
    r.add_argument("--min-requests", type=int)
    r.add_argument("--requests", help="requests per cell: N for every corpus, or corpus=N,...; "
                   "all: every item of the cell once")
    r.add_argument("--duration", type=int, help="sessions cells: seconds of turns (default 300)")
    r.add_argument("--tool-time", action="store_true", help="sessions cells: wait each turn's recorded tool time")
    r.add_argument("--split", choices=("public", "hidden"), help="hidden: the keyed held-out share (needs the key)")
    r.add_argument("--tag", help="opens every prompt (default: the spec's hash, or the clock on an engine with no cache "
                   "flush); a rerun into --out keeps its first tag")
    r.add_argument("--extra", help="JSON object sent with every request, e.g. an engine's own fields")
    r.add_argument("--logprobs", type=int, metavar="K", help="log every token's top K logprobs (for infer-bench l0 --runs)")
    r.add_argument("--measure", type=csv, help="power,memory: sampled through each cell (nvidia-smi, tegrastats, powermetrics)")
    r.add_argument("--engine-traces", metavar="DIR", help="where Hibana, started with HIBANA_TRACES=DIR, writes its request "
                   "traces: accepted length on copied and on new tokens apart (copying.py)")
    r.add_argument("--token-ids", action="store_true", help="the same split from vLLM: every chunk comes with its token ids, and the first "
                   "with the prompt's, which costs a long prompt some milliseconds")
    r.add_argument("--engine-pid", type=int, help="with --measure memory: also the engine process's resident memory")
    r.add_argument("--engine", default="openai", help="an engine of evals/workloads/bench_v1.json (flush, self-description)")
    r.add_argument("--engine-version", default="", help="the engine's version and configuration, recorded in run.json")
    r.add_argument("--model", help="served model name (default: the first of /v1/models)")
    r.add_argument("--api-key")
    r.add_argument("--save-baseline", action="store_true", help="store the finished run as the baseline of its spec")
    r.add_argument("--baselines", help="the baseline store (default: $HIBANA_RESULTS/infer-bench/baselines)")
    r.set_defaults(fn=run)
    p = sub.add_parser("report", help="a run's cells; with a base run, the ratio of steady-state tok/s to it")
    p.add_argument("run")
    p.add_argument("base", nargs="?")
    p.add_argument("--reference", help="apply the reference checks against this run of the same spec, from the logs")
    p.set_defaults(fn=report)
    g = sub.add_parser("grade", help="score a run's graded requests from its log (no server needed)")
    g.add_argument("run")
    g.add_argument("--force", action="store_true", help="grade again cells already graded")
    g.set_defaults(fn=grade_cmd)
    c = sub.add_parser("compare", help="two runs of one spec: speed ratios, tau, paired quality and a verdict")
    c.add_argument("base", help="the base run, or with no second run the candidate (its base found in the store)")
    c.add_argument("cand", nargs="?")
    c.add_argument("--baselines", help="the baseline store (default: $HIBANA_RESULTS/infer-bench/baselines)")
    c.add_argument("--base-version", help="the stored baseline's engine version, when the store holds several")
    c.add_argument("--json", help="also write the comparison here")
    c.set_defaults(fn=compare_cmd)
    sc = sub.add_parser("scorecard", help="the headline cells of a run, each with its accuracy badge")
    sc.add_argument("run")
    sc.add_argument("--gate", help="a gate result (JSON, or a directory holding gate.json) for the run's configuration")
    sc.add_argument("--json", help="also write the scorecard here")
    sc.set_defaults(fn=scorecard_cmd)
    ri = sub.add_parser("rsi", help="one JSON: the headline objective, null unless every cell is valid and L2 passed")
    ri.add_argument("run")
    ri.add_argument("--gate", help="a gate result (JSON, or a directory holding gate.json)")
    ri.add_argument("--baseline", help="a run of the same spec: the objective becomes the geometric mean of ratios to it")
    ri.add_argument("--out", help="where to write the JSON (default RUN/rsi.json)")
    ri.set_defaults(fn=rsi_cmd)
    pr = sub.add_parser("pressure", help="graded cells under load against closed:1, paired, with a verdict")
    pr.add_argument("run")
    pr.add_argument("loaded", nargs="?", help="the loaded cells from this run instead (same sampling and model)")
    pr.add_argument("--json", help="also write the result here")
    pr.set_defaults(fn=pressure_cmd)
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
    from evals.infer_bench import core, damage, gate, gather, hidden, perf
    core.add_parser(sub)
    damage.add_parser(sub)
    perf.add_parser(sub)
    gather.add_parser(sub)
    gate.add_parser(sub)
    hidden.add_parser(sub)
    args = ap.parse_args(argv)
    return args.fn(args)


if __name__ == "__main__":
    sys.exit(main())
