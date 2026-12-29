"""The load sweep: `agents:N/T` keeps N coding agents working at once and scores T turns of each.

After AgentX (InferenceX's agentic benchmark): recorded agent sessions replayed as a closed loop, each agent starting
25-75% into a session, waiting its recorded tool time between turns, warmed up before anything counts. Unlike AgentX
the text is the recorded text and the engine drafts for itself, so the accepted length is measured, not assumed.

The work is fixed, so a faster engine is not handed other turns than a slower one:
- agent i replays the same sessions from the same turn in every run of a spec, and its first T turns after one warm-up
  turn are the scored ones;
- each turn generates its recorded output length (`ignore_eos`), so a longer or shorter reply changes nothing;
- an agent that is done keeps sending unscored turns until the last one is, so every scored turn runs beside N - 1
  others, and an agent the engine starves makes the cell longer instead of dropping out of it.

A cell gives a point of the frontier, on AgentX's axes:
- tok_s: output tokens a second over all agents, N x the scored tokens / the seconds the agents took for them;
- interactivity: the decode rate the slowest tenth of the turns stays under (p10 of (tokens - 1) / (last - first)).
Decode rate alone can be raised by holding the first token back, so the comparison (perf.py) reads whole turns: `busy_s`,
the seconds from sending each scored turn to its last byte, summed.

The replay has 8 sessions: past 8 agents the same sessions run again, each agent under its own namespace (nothing is
shared between them) and from its own starting turn.
"""
from __future__ import annotations

import json
import random
import statistics
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from evals import agent_replay
from evals.infer_bench import client, hidden, metrics, sessions, speculation

SAMPLING = {"temperature": 0.7, "top_p": 0.8, "top_k": 20, "min_p": 0.0}  # agentperf-local's, as sessions cells use
WARMUP_TURNS = 1
PRIMERS = 8  # primed at once: enough to fill the cache soon, few enough for an engine that queues little


def parse(dispatch: str) -> tuple[int, int]:
    """N and T of `agents:N/T`."""
    try:
        n, t = (int(x) for x in dispatch.removeprefix("agents:").split("/"))
        assert dispatch.startswith("agents:") and n >= 1 and t >= 1
        return n, t
    except (ValueError, AssertionError):
        raise SystemExit(f"infer-bench: dispatch {dispatch!r} is not agents:N/T (N agents, T scored turns each)") from None


def turns_of(tasks: list[dict], agent: int, seed: int):
    """An agent's turns, without end: a session joined 25-75% of the way in, then the next sessions from their start.
    Yields (visit, task, row); the first row is the one before the start, which primes the cache."""
    first = tasks[agent % len(tasks)]["rows"]
    rng = random.Random(f"{seed}:{agent}")
    start = max(1, min(len(first) - 1, round(rng.uniform(0.25, 0.75) * len(first)))) if len(first) > 1 else 0
    visit = 0
    while True:
        task = tasks[(agent + visit) % len(tasks)]
        for row in task["rows"][max(0, start - 1) if visit == 0 else 0:]:
            yield visit, task, row
        visit += 1


def body(spec, model: str, row: dict, ns: str, thinking: str) -> dict:
    b = {"model": model, "messages": agent_replay.isolate(row["messages"], ns), "max_tokens": row["target_output_tokens"],
         "ignore_eos": True, **SAMPLING}
    if thinking in ("on", "off"):
        b["chat_template_kwargs"] = {"enable_thinking": thinking == "on"}
    if row.get("tools"):
        b.update(tools=row["tools"], tool_choice="none")
    return {**b, **spec.extra}


def fault(rec: dict, target: int, exact: bool) -> str | None:
    """Why a turn did not do its work. The characters are counted here: a token count is the engine's own word."""
    if rec.get("error"):
        return rec["error"]
    n = (rec.get("usage") or {}).get("completion_tokens") or 0
    if exact and n < target:
        return f"{n} of {target} tokens"
    if (chars := sum(c for _, c in rec["chunks"])) < n:
        return f"{chars} characters for {n} reported tokens"
    return None


def summarize(recs: list[dict], n: int) -> dict:
    """A cell's point from its log; `scored` marks the turns that count."""
    scored = [r for r in recs if r["scored"]]
    good = [r for r in scored if not r["fault"] and r["chunks"]]
    by_agent: dict[int, list[dict]] = {}
    for r in good:
        by_agent.setdefault(r["agent"], []).append(r)
    span = sum(max(r["done"] for r in rs) - min(r["sent"] for r in rs) for rs in by_agent.values())
    out = sum(metrics.tokens(r) for r in good)
    ttft = [r["chunks"][0][0] - r["sent"] for r in good]
    rates = [(metrics.tokens(r) - 1) / (r["chunks"][-1][0] - r["chunks"][0][0]) for r in good
             if metrics.tokens(r) > 1 and r["chunks"][-1][0] > r["chunks"][0][0]]
    usage = [r["usage"] or {} for r in good]
    prompt = sum(u.get("prompt_tokens") or 0 for u in usage)
    cached = [c for u in usage if (c := (u.get("prompt_tokens_details") or {}).get("cached_tokens")) is not None]
    failed = len(scored) - len(good)
    r3 = lambda v: None if v is None else round(v, 3)  # noqa: E731
    return {"concurrency": n, "agents": n, "requests": len(scored), "unscored": len(recs) - len(scored),
            "window_s": r3(max(r["done"] for r in good) - min(r["sent"] for r in good)) if good else None,
            "steady_tps": round(n * out / span, 2) if span else None,
            "interactivity": round(metrics.percentile(rates, 10), 2) if rates else None,
            "per_request_tps_p50": round(statistics.median(rates), 2) if rates else None,
            "per_request_tps_p10": round(metrics.percentile(rates, 10), 2) if rates else None,
            "busy_s": r3(sum(r["done"] - r["sent"] for r in good)),
            "turn_p90_s": r3(metrics.percentile([r["done"] - r["sent"] for r in good], 90)),
            "ttft_p50_s": r3(statistics.median(ttft)) if ttft else None, "ttft_p99_s": r3(metrics.percentile(ttft, 99)),
            "output_tokens": out, "prompt_tokens": prompt,
            "cached_share": round(sum(cached) / prompt, 4) if cached and prompt else None,
            "repetitive": sum("repetitive" in metrics.flags(r) for r in good),
            "invalid": [f"{failed} of {len(scored)} scored turns failed: "
                        + next((r["fault"] for r in scored if r["fault"]), "nothing streamed")] if failed else None}


def run_cell(url: str, key: str | None, model: str, spec, corpus: str, dispatch: str, cell: Path, tag: str,
             thinking: str, engine: str) -> dict:
    n, t = parse(dispatch)
    tasks = hidden.select([{**x, "id": x["task_id"]} for x in agent_replay.load_tasks(sessions.replay_dir(corpus))],
                          spec.split, hidden.key(), f"{corpus} sessions")
    if not tasks:
        raise SystemExit(f"infer-bench: corpus {corpus!r} has no {spec.split} conversations")
    plans = [turns_of(tasks, i, spec.seed) for i in range(n)]
    fields = speculation.request_fields(engine)
    make = lambda i, visit, row: {**body(spec, model, row, agent_replay.namespace(random.Random(f"{tag}:{i}:{visit}")),  # noqa: E731
                                         thinking), **fields}
    with ThreadPoolExecutor(min(n, PRIMERS)) as pool:
        def prime(i: int) -> dict:
            visit, _, row = next(plans[i])
            return client.stream(url, {**make(i, visit, row), "max_tokens": 1}, time.monotonic(), key)
        if errors := [r["error"] for r in pool.map(prime, range(n)) if r["error"]]:
            raise SystemExit(f"infer-bench: {len(errors)} of {n} agents could not start: {errors[0]}")
    before = speculation.snapshot(url, engine)
    t0, lock, log, left = time.monotonic(), threading.Lock(), [], [n * t]

    def agent(i: int) -> None:
        for k, (visit, task, row) in enumerate(plans[i]):
            with lock:
                if left[0] <= 0:
                    return
            b = make(i, visit, row)
            r = client.stream(url, b, t0, key)
            r.update(item=row["turn_id"], agent=i, turn=k - WARMUP_TURNS, task=task["task_id"],
                     scored=WARMUP_TURNS <= k < WARMUP_TURNS + t, target=row["target_output_tokens"],
                     fault=fault(r, row["target_output_tokens"], b["ignore_eos"]))
            with lock:
                log.append(r)
                left[0] -= r["scored"]
                if r["fault"] and sum(bool(x["fault"]) for x in log) > max(4, n):
                    left[0] = 0  # a broken engine answers at once: do not hammer it to the end of the sessions
            time.sleep((row.get("simulated_tool_delay_ms_after") or 0) / 1000)

    threads = [threading.Thread(target=agent, args=(i,), daemon=True) for i in range(n)]
    for th in threads:
        th.start()
    for th in threads:
        th.join()
    after = speculation.snapshot(url, engine)
    log.sort(key=lambda r: (r["agent"], r["turn"]))
    with open(cell / "requests.jsonl", "w") as f:
        f.writelines(json.dumps(r) + "\n" for r in log)
    s = summarize(log, n)
    if s["requests"] < n * t and not s["invalid"]:
        s["invalid"] = [f"{s['requests']} of {n * t} scored turns ran"]
    # over the unscored turns too: the server's counters do not tell them apart
    return {**s, "spec": speculation.cell(engine, before, after, log)}
