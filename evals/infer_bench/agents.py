"""The load sweep: `agents:N/T` keeps N coding agents working at once and scores T turns of each.

After AgentX (InferenceX's agentic benchmark): agent sessions replayed as a closed loop, each agent joining 25-75% into
a session and warmed up before anything counts. Unlike AgentX the text is real and the engine drafts for itself, so
the accepted length is measured, not assumed.

Sessions (corpus `claude-code`): 64 Claude Code sessions of NVIDIA's Open-SWE-Traces (CC-BY-4.0), one repository each
under a permissive licence, at least 30 turns and 60K to 250K tokens long, written by Qwen3.8-Flash-Next with thinking
on. Every one of up to 64 agents has its own. They hold one request from a person and no tool times, so an agent sends
its next turn at once: more load than a person's session gives. `agent` and `recorded:DIR` replays work too, with the
tool times they recorded.

A turn is answered as the model would: thinking on, SAMPLING, stopping by itself. Forcing the recorded length instead
wrote about half the text past the model's own stop (54% on Flash-Next, 42% on Muse, over 80 turns of `agent`), and a
drafter is not measured on that.

The work is still fixed, so neither the length of the replies nor a faster engine changes it:
- agent i replays the same sessions from the same turn in every run of a spec, and its first T turns after one warm-up
  turn are the scored ones; an agent that is done keeps sending unscored turns until the last one is, so an agent the
  engine starves makes the cell longer instead of dropping out of it;
- a cell is charged for the recorded replies: `work_s` = the seconds waited for first tokens + the recorded tokens x the
  seconds a token took after the first one, pooled over the scored turns.

A cell gives a point of the frontier, on AgentX's axes:
- tok_s: N x the recorded tokens / work_s, the output rate over all agents;
- interactivity: the decode rate the slowest tenth of the turns stays under (turns of at least RATE_TOKENS).
`reply_ratio`, the tokens written over the recorded ones, is shown beside them: replies that grow cost a user time that
the charge leaves out. Holding a first token back moves decoding into the wait, which the charge counts whole; it can
gain no more than the replies fall short of the recorded ones.
"""
from __future__ import annotations

import hashlib
import json
import random
import statistics
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from evals import agent_replay
from evals.infer_bench import client, copying, hidden, metrics, sessions, speculation

SAMPLING = {"temperature": 1.0, "top_p": 0.95, "top_k": 20}  # the publishers' settings for the models served here
MAX_TOKENS = 8192  # a reply's cap; a recorded length counts up to it (the longest are over 17,000)
WARMUP_TURNS = 1
PRIMERS = 8  # primed at once: enough to fill the cache soon, few enough for an engine that queues little
RATE_TOKENS = 32  # below it a turn's own rate says little: a few chunks
MIN_CHARS = 1.5  # characters a token, over a cell: replies of these sessions hold 3 to 4
CLAUDE_CODE = {"sessions": 64, "turns": 30, "tokens": (60_000, 250_000)}


def parse(dispatch: str) -> tuple[int, int]:
    """N and T of `agents:N/T`."""
    try:
        n, t = (int(x) for x in dispatch.removeprefix("agents:").split("/"))
        assert dispatch.startswith("agents:") and n >= 1 and t >= 1
        return n, t
    except (ValueError, AssertionError):
        raise SystemExit(f"infer-bench: dispatch {dispatch!r} is not agents:N/T (N agents, T scored turns each)") from None


def claude_code() -> list[dict]:
    """The pinned sessions, made once from the pinned file and kept beside it: their messages once, a row a turn."""
    from evals import datasets
    path = datasets.ROOT / "open-swe-traces" / f"sessions-{CLAUDE_CODE['sessions']}-v2.jsonl"
    if not path.is_file():
        datasets.ensure([datasets.SWE_TRACES_FILE])
        made = "".join(json.dumps(t, ensure_ascii=False) + "\n" for t in pick_sessions(datasets.ROOT / datasets.SWE_TRACES_FILE))
        path.with_suffix(".tmp").write_text(made, encoding="utf-8")
        path.with_suffix(".tmp").rename(path)
    with open(path, encoding="utf-8", newline="\n") as f:
        return [json.loads(line) for line in f]


def pick_sessions(parquet: Path) -> list[dict]:
    import pyarrow.parquet as pq
    tok = copying.tokenizer()
    count = lambda text: len(tok.encode(text, add_special_tokens=False).ids)  # noqa: E731
    out, repos, (low, high) = [], set(), CLAUDE_CODE["tokens"]
    for batch in pq.ParquetFile(parquet).iter_batches(batch_size=50, columns=["repo", "license", "trajectory_id", "messages", "tools"]):
        for r in batch.to_pylist():
            replies = sum(m["role"] == "assistant" for m in r["messages"])
            if r["repo"] in repos or replies < CLAUDE_CODE["turns"] or r["license"] not in ("MIT", "Apache-2.0", "BSD-3-Clause", "BSD-2-Clause"):
                continue
            messages = [{k: v for k, v in m.items() if v is not None} for m in r["messages"]]
            size = [count(copying.reply_text(m) if m["role"] == "assistant" else m.get("content") or "") for m in messages]
            tools = [json.loads(t) if isinstance(t, str) else t for t in r["tools"]]
            before = count(json.dumps(tools))
            if not low <= before + sum(size) <= high:
                continue
            rows = []
            for i, m in enumerate(messages):
                if m["role"] == "assistant":
                    rows.append({"turn_id": f"{r['trajectory_id']}:{len(rows):04d}", "upto": i, "recorded_prompt_tokens": before,
                                 "target_output_tokens": size[i]})
                before += size[i]
            repos.add(r["repo"])
            out.append({"task_id": r["trajectory_id"], "repo": r["repo"], "license": r["license"], "tools": tools,
                        "messages": messages, "rows": rows})
            copying.label(out[-1], tok, lambda row: copying.reply_text(messages[row["upto"]]))  # noqa: B023  used at once
            if len(out) == CLAUDE_CODE["sessions"]:
                return out
    raise SystemExit(f"infer-bench: {parquet} holds only {len(out)} sessions that fit")


def by_level(tasks: list[dict], recs: list[dict]) -> dict:
    """One agent's turns grouped by how much their recorded reply copies: decode rate and accepted length, beside what
    the lookup drafter would accept on the replies this engine wrote (copying.py). `moved`: the share of turns whose own
    reply falls in another level than the recorded one."""
    live = {r["item"]: r for r in recs}
    said = lambda r: copying.reply_text({"reasoning_content": r["reasoning"], "content": r["text"],  # noqa: E731
                                         "tool_calls": [{"function": c} for c in r.get("tool_calls") or []]})
    groups: dict[str, list] = {name: [] for name, _ in copying.LEVELS}
    tok, seen = copying.tokenizer(), {r["task"] for r in recs}
    for task in (t for t in tasks if t["task_id"] in seen):
        for row, hits in copying.replies(task, tok, lambda row: said(live[row["turn_id"]]) if row["turn_id"] in live else None):
            groups[row["level"]].append((live[row["turn_id"]], hits))
    out = {}
    for name, found in groups.items():
        ts, specs, n = [timing(r) for r, _ in found], [r.get("spec") or {} for r, _ in found], sum(len(h) for _, h in found)
        decode, rounds = sum(t["decode"] for t in ts), sum(s.get("req_rounds") or 0 for s in specs)
        out[name] = {"turns": len(found), "tokens": sum(metrics.tokens(r) for r, _ in found),
                     "decode_tps": round(sum(t["tokens"] for t in ts) / decode, 2) if decode else None,
                     "accept_length": round(sum(s.get("emitted") or 0 for s in specs) / rounds, 3) if rounds else None,
                     "ngram_accept_length": round(n / sum(copying.rounds(h) for _, h in found), 3) if n else None,
                     "copied": round(sum(sum(h) for _, h in found) / n, 3) if n else None,
                     "moved": round(sum(copying.level(sum(h) / max(1, len(h))) != name for _, h in found) / len(found), 3) if found else None}
    return out


def load(corpus: str) -> list[dict]:
    if corpus == "claude-code":
        return claude_code()
    if corpus.startswith("traces:"):
        from evals.infer_bench import gather
        return gather.load(Path(corpus.split(":", 1)[1]).expanduser())
    return agent_replay.load_tasks(sessions.replay_dir(corpus))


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


def body(spec, model: str, task: dict, row: dict, ns: str, thinking: str) -> dict:
    messages = row["messages"] if "messages" in row else task["messages"][:row["upto"]]
    seed = int.from_bytes(hashlib.sha256(f"{spec.seed}:{row['turn_id']}".encode()).digest()[:4], "big")
    b = {"model": model, "messages": agent_replay.isolate(messages, ns), "max_tokens": MAX_TOKENS, **SAMPLING, "seed": seed}
    if thinking in ("on", "off"):
        b["chat_template_kwargs"] = {"enable_thinking": thinking == "on"}
    if tools := row.get("tools") or task.get("tools"):
        b["tools"] = tools
    return {**b, **spec.extra}


def timing(r: dict) -> dict:
    """What a scored turn adds to the charge: the wait for its first token, the seconds and tokens after it (to the end
    of the request: an engine may send a whole tool call last), and the tokens it is charged for."""
    first = r["chunks"][0][0]
    return {"wait": first - r["sent"], "decode": r["done"] - first, "tokens": metrics.tokens(r) - 1, "target": r["target"]}


def work(ts: list[dict]) -> float | None:
    """Seconds the recorded replies would have taken at the cell's waits and its pooled rate."""
    n = sum(t["tokens"] for t in ts)
    return sum(t["wait"] for t in ts) + sum(t["target"] for t in ts) * sum(t["decode"] for t in ts) / n if n > 0 else None


def summarize(recs: list[dict], n: int) -> dict:
    """A cell's point from its log; `scored` marks the turns that count."""
    scored = [r for r in recs if r["scored"]]
    good = [r for r in scored if not r["error"] and r["chunks"] and metrics.tokens(r)]
    ts = [timing(r) for r in good]
    seconds, target, out = work(ts), sum(t["target"] for t in ts), sum(metrics.tokens(r) for r in good)
    ttft = [t["wait"] for t in ts]
    rates = [t["tokens"] / t["decode"] for t in ts if t["tokens"] >= RATE_TOKENS and t["decode"] > 0]
    usage = [r["usage"] or {} for r in good]
    prompt = sum(u.get("prompt_tokens") or 0 for u in usage)
    cached = [c for u in usage if (c := (u.get("prompt_tokens_details") or {}).get("cached_tokens")) is not None]
    chars = sum(c for r in good for _, c in r["chunks"])
    reasons = []
    if failed := len(scored) - len(good):
        reasons.append(f"{failed} of {len(scored)} scored turns failed: " + next((r["error"] for r in scored if r["error"]), "an empty reply"))
    if chars < MIN_CHARS * out:  # a token count is the engine's own word
        reasons.append(f"{chars} characters for {out} reported tokens")
    broken = sum("repetitive" in metrics.flags(r) for r in good)
    if broken > metrics.INVALID_SHARE * len(scored):
        reasons.append(f"{broken} of {len(scored)} replies repeat themselves")
    r3 = lambda v: None if v is None else round(v, 3)  # noqa: E731
    return {"concurrency": n, "agents": n, "requests": len(scored), "unscored": len(recs) - len(scored),
            "window_s": r3(max(r["done"] for r in good) - min(r["sent"] for r in good)) if good else None,
            "work_s": r3(seconds), "steady_tps": round(n * target / seconds, 2) if seconds else None,
            "interactivity": round(metrics.percentile(rates, 10), 2) if rates else None,
            "decode_tps": round(sum(t["tokens"] for t in ts) / d, 2) if (d := sum(t["decode"] for t in ts)) else None,
            "per_request_tps_p50": round(statistics.median(rates), 2) if rates else None,
            "per_request_tps_p10": round(metrics.percentile(rates, 10), 2) if rates else None,
            "ttft_p50_s": r3(statistics.median(ttft)) if ttft else None, "ttft_p99_s": r3(metrics.percentile(ttft, 99)),
            "turn_p90_s": r3(metrics.percentile([r["done"] - r["sent"] for r in good], 90)),
            "output_tokens": out, "reply_ratio": r3(out / target) if target else None, "prompt_tokens": prompt,
            "prompt_p50": statistics.median([u.get("prompt_tokens") or 0 for u in usage]) if usage else None,
            "cached_share": round(sum(cached) / prompt, 4) if cached and prompt else None,
            "capped": sum(r["finish"] == "length" for r in good), "repetitive": broken, "invalid": reasons or None}


def run_cell(url: str, key: str | None, model: str, spec, corpus: str, dispatch: str, cell: Path, tag: str,
             thinking: str, engine: str) -> dict:
    n, t = parse(dispatch)
    tasks = hidden.select([{**x, "id": x["task_id"]} for x in load(corpus)],
                          spec.split, hidden.key(), f"{corpus} sessions")
    if not tasks:
        raise SystemExit(f"infer-bench: corpus {corpus!r} has no {spec.split} conversations")
    plans = [turns_of(tasks, i, spec.seed) for i in range(n)]
    fields = speculation.request_fields(engine)
    make = lambda i, visit, task, row: {**body(spec, model, task, row, agent_replay.namespace(random.Random(f"{tag}:{i}:{visit}")),  # noqa: E731
                                         thinking), **fields}
    with ThreadPoolExecutor(min(n, PRIMERS)) as pool:
        def prime(i: int) -> dict:
            visit, task, row = next(plans[i])
            return client.stream(url, {**make(i, visit, task, row), "max_tokens": 1}, time.monotonic(), key)
        if errors := [r["error"] for r in pool.map(prime, range(n)) if r["error"]]:
            raise SystemExit(f"infer-bench: {len(errors)} of {n} agents could not start: {errors[0]}")
    before = speculation.snapshot(url, engine)
    t0, lock, log, left = time.monotonic(), threading.Lock(), [], [n * t]

    def agent(i: int) -> None:
        for k, (visit, task, row) in enumerate(plans[i]):
            with lock:
                if left[0] <= 0:
                    return
            b = make(i, visit, task, row)
            a = speculation.snapshot(url, engine) if n == 1 else None
            r = client.stream(url, b, t0, key)
            if n == 1:  # alone on the server, a turn's counters are its own
                r["spec"] = speculation.cell(engine, a, speculation.snapshot(url, engine), [r])
            r.update(item=row["turn_id"], agent=i, turn=k - WARMUP_TURNS, task=task["task_id"],
                     scored=WARMUP_TURNS <= k < WARMUP_TURNS + t, target=min(row["target_output_tokens"], MAX_TOKENS))
            with lock:
                log.append(r)
                left[0] -= r["scored"]
                if r["error"] and sum(bool(x["error"]) for x in log) > max(4, n):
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
    if n == 1 and tasks[0]["rows"][0].get("level"):
        s["levels"] = by_level(tasks, [r for r in log if r["scored"] and not r["error"] and r["chunks"] and metrics.tokens(r)])
    if corpus.startswith("traces:"):
        s["set"] = sessions.set_digest(corpus)
    # over the unscored turns too: the server's counters do not tell them apart
    return {**s, "spec": speculation.cell(engine, before, after, log)}
