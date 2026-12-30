"""The load sweep: `agents:N/T` keeps N coding agents working at once and scores T turns of each; `agents:N/Kq` scores
the same K turns of every session at any N.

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

`agents:N/Tp` is N/T with the pauses kept, for sets that recorded them (traces:SET): after a turn the agent is silent for the seconds its
tool took, or for a person's: reading, thinking, typing. The model that played the user answered at once, so a person's
pause is drawn from what TraceLab measured (arXiv 2606.30560: Claude Code and Codex, 52 people; median 1.4 minutes, a tenth
over 20.6), the same for a turn in every run, and none lasts over PAUSE_CAP. An agent joins somewhere within the pause before its first turn. More agents
than an engine can serve at once are then normal, and what they leave in the cache competes for room. tok_s divides by the pauses too:
it is what N such agents draw. work_s and the agents' speed leave them out: no engine can shorten them.

`agents:N/Kq` compares loads, and sessions, on fixed turns (K 4, 2 or 1). Every session has four, one drawn from each
quarter of its final context; K below 4 takes K of them, in turn over the sessions. N agents take N sessions at a time (never more agents than
sessions: two on one would share its cache). For each of their turns, the conversation up to the reply before it is
loaded into the cache by all N first; then they start together, each with up to STAGGER_TOKENS of the turn before, unscored,
so that the scored ones do not all begin at once, and an agent that is done goes on with its session, unscored, until the last
one is. What a turn adds to the cached text is marked with the round's name, so no other round has loaded it.

A cell gives a point of the frontier, on AgentX's axes:
- tok_s: N x the recorded tokens / work_s, the output rate over all agents;
- agent_tps_p10: the speed the slowest tenth of the agents get over whole turns, from the request to the last token, thinking
  included: an agent's recorded tokens over its own work_s. Waiting in a queue counts, but over all of an agent's turns, so
  that a short reply does not make its first token decide. The decode rate alone (per_request_tps_p10, turns of at least RATE_TOKENS) and the time to
  the first token are shown and decide nothing.
`reply_ratio`, the tokens written over the recorded ones, is shown beside them: replies that grow cost a user time that
the charge leaves out. Holding a first token back moves decoding into the wait, which the charge counts whole; it can
gain no more than the replies fall short of the recorded ones.
"""
from __future__ import annotations

import hashlib
import json
import math
import random
import statistics
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from evals import agent_replay
from evals.infer_bench import client, copying, hidden, metrics, sessions, speculation
from evals.infer_bench import spec as specs

SAMPLING = {"temperature": 1.0, "top_p": 0.95, "top_k": 20}  # Qwen's; another model's own with --sampling model-card
STAGGER_TOKENS = 512
MAX_TOKENS = 8192  # a reply's cap; a recorded length counts up to it (the longest are over 17,000)
WARMUP_TURNS = 1
PRIMERS = 8  # primed at once: enough to fill the cache soon, few enough for an engine that queues little
RATE_TOKENS = 32  # below it a turn's own rate says little: a few chunks
PERSON = (84.0, 2.098)  # seconds a person takes: the median, and the spread of the logarithm that puts a tenth over 20.6 minutes
PAUSE_CAP = 300.0  # of any pause: a longer one keeps a run waiting and leaves the cache as this one does
MIN_CHARS = 1.5  # characters a token, over a cell: replies of these sessions hold 3 to 4
CLAUDE_CODE = {"sessions": 64, "turns": 30, "tokens": (60_000, 250_000)}


def parse(dispatch: str) -> tuple[int, int]:
    """N and T of `agents:N/T[p]`, or N and K of `agents:N/Kq`."""
    try:
        n, t = (int(x) for x in dispatch.removeprefix("agents:").removesuffix("q").removesuffix("p").split("/"))
        assert dispatch.startswith("agents:") and n >= 1 and t >= 1 and (t in (1, 2, 4) or not fixed(dispatch))
        return n, t
    except (ValueError, AssertionError):
        raise SystemExit(f"infer-bench: dispatch {dispatch!r} is not agents:N/T[p] (N agents, T scored turns each; p: with their pauses) or agents:N/Kq "
                         "(K = 1, 2 or 4 fixed turns of every session)") from None


def fixed(dispatch: str) -> bool:
    return dispatch.endswith("q")


def paused(dispatch: str) -> bool:
    return dispatch.endswith("p")


def pause(row: dict, seed: int) -> float:
    """Seconds of silence after a turn. A session's last one is followed by a person's: the next piece of work."""
    if row.get("then") == "tool":
        return min(row["tool_seconds"], PAUSE_CAP)
    median, spread = PERSON
    return min(median * math.exp(random.Random(f"{seed}:{row['turn_id']}:pause").gauss(0, spread)), PAUSE_CAP)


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


def load(corpus: str) -> list[dict]:
    if corpus == "claude-code":
        return claude_code()
    if corpus.startswith("traces:"):
        from evals.infer_bench import gather
        return gather.picked(corpus)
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


def quarters(task: dict, seed: int) -> list[int]:
    """One row from each quarter of the session's final context, never the first row: it has no turn before it."""
    at = [r["recorded_prompt_tokens"] for r in task["rows"]]
    rng, out = random.Random(f"{seed}:{task['task_id']}"), []
    if len(at) < 2:
        raise SystemExit(f"infer-bench: session {task['task_id']} has one turn, and fixed turns need the one before")
    for q in range(4):
        low, high = q * at[-1] / 4, (q + 1) * at[-1] / 4
        inside = [i for i in range(1, len(at)) if low < at[i] <= high]
        out.append(rng.choice(inside) if inside else min(range(1, len(at)), key=lambda i: abs(at[i] - (low + high) / 2)))
    return out


def rounds(sessions: int, n: int, k: int, seed: int) -> list[list[tuple[int, int, bool]]]:
    """What the N agents do together: (session, quarter, scored) each. The quarters are mixed within a round, and the last
    sessions share theirs with some that are done, unscored, so that every round has N agents."""
    order = list(range(sessions))
    random.Random(f"{seed}:order").shuffle(order)
    out = []
    for at in range(0, sessions, n):
        block = [(order[(at + i) % sessions], at + i < sessions) for i in range(n)]
        out += [[(j, (r * 4 // k + at + i) % 4, scored) for i, (j, scored) in enumerate(block)] for r in range(k)]
    return out


def marked(task: dict, row: int, name: str) -> dict:
    """The session with `name` in the reply before `row`, the first text that turn adds to what is cached."""
    at, messages = task["rows"][row - 1]["upto"], list(task["messages"])
    m = messages[at]
    messages[at] = {**m, "content": f"[{name}] {m.get('content') or ''}",
                    **({"reasoning_content": f"[{name}] {m['reasoning_content']}"} if m.get("reasoning_content") else {})}
    return {**task, "messages": messages}


def body(spec, model: str, task: dict, row: dict, ns: str, thinking: str) -> dict:
    messages = row["messages"] if "messages" in row else task["messages"][:row["upto"]]
    seed = int.from_bytes(hashlib.sha256(f"{spec.seed}:{row['turn_id']}".encode()).digest()[:4], "big")
    b = {"model": model, "messages": agent_replay.isolate(messages, ns), "max_tokens": MAX_TOKENS,
         **(SAMPLING if spec.sampling == "greedy" else specs.sampling(spec.sampling)), "seed": seed}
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


def agent_speeds(good: list[dict]) -> list[float]:
    """Each agent's tokens a second over its whole turns; with fixed turns, where agents take the sessions in turn, each session's."""
    by: dict = {}
    for r in good:
        by.setdefault(r["task"] if "step" in r else r["agent"], []).append(timing(r))
    return [sum(t["target"] for t in ts) / s for ts in by.values() if (s := work(ts))]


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
            "work_s": r3(seconds), "steady_tps": round(n * target / (seconds + sum(r.get("pause", 0) for r in good)), 2) if seconds else None,
            "agent_tps_p10": round(metrics.percentile(speeds, 10), 2) if (speeds := agent_speeds(good)) else None,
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
    if paused(dispatch) and not all("then" in r for x in tasks for r in x["rows"][:-1]):
        raise SystemExit(f"infer-bench: {corpus} sessions hold no pauses; agents:N/Tp takes sets of infer-bench gather that do")
    fields = speculation.request_fields(engine)
    if fixed(dispatch):
        before, t0 = speculation.snapshot(url, engine), time.monotonic()
        log = fixed_turns(url, key, model, spec, tasks, n, t, tag, thinking, fields, t0)
        return finish(cell, corpus, engine, url, before, log, n, t * len(tasks))
    plans = [turns_of(tasks, i, spec.seed) for i in range(n)]
    make = lambda i, visit, task, row: {**body(spec, model, task, row, agent_replay.namespace(random.Random(f"{tag}:{i}:{visit}")),  # noqa: E731
                                         thinking), **fields}
    joined: dict[int, dict] = {}
    with ThreadPoolExecutor(min(n, PRIMERS)) as pool:
        def prime(i: int) -> dict:
            visit, task, row = next(plans[i])
            joined[i] = row
            return client.stream(url, {**make(i, visit, task, row), "max_tokens": 1}, time.monotonic(), key)
        if errors := [r["error"] for r in pool.map(prime, range(n)) if r["error"]]:
            raise SystemExit(f"infer-bench: {len(errors)} of {n} agents could not start: {errors[0]}")
    before = speculation.snapshot(url, engine)
    t0, lock, log, left, over = time.monotonic(), threading.Lock(), [], [n * t], threading.Event()

    def agent(i: int) -> None:
        if paused(dispatch):
            over.wait(pause(joined[i], spec.seed) * random.Random(f"{spec.seed}:{i}:joins").random())
        for k, (visit, task, row) in enumerate(plans[i]):
            with lock:
                if left[0] <= 0:
                    return
            b = make(i, visit, task, row)
            r = client.stream(url, b, t0, key)
            r.update(item=row["turn_id"], agent=i, turn=k - WARMUP_TURNS, task=task["task_id"],
                     scored=WARMUP_TURNS <= k < WARMUP_TURNS + t, target=min(row["target_output_tokens"], MAX_TOKENS),
                     **{k: task[k] for k in ("kind", "target_tokens") if k in task}, **({"pause": round(pause(row, spec.seed), 2)} if paused(dispatch) else {}))
            with lock:
                log.append(r)
                left[0] -= r["scored"]
                if r["error"] and sum(bool(x["error"]) for x in log) > max(4, n):
                    left[0] = 0  # a broken engine answers at once: do not hammer it to the end of the sessions
                if left[0] <= 0:
                    over.set()
            over.wait(r["pause"] if paused(dispatch) else (row.get("simulated_tool_delay_ms_after") or 0) / 1000)

    threads = [threading.Thread(target=agent, args=(i,), daemon=True) for i in range(n)]
    for th in threads:
        th.start()
    for th in threads:
        th.join()
    return finish(cell, corpus, engine, url, before, log, n, n * t)


def fixed_turns(url: str, key: str | None, model: str, spec, tasks: list[dict], n: int, k: int, tag: str, thinking: str,
                fields: dict, t0: float) -> list[dict]:
    if n > len(tasks):
        raise SystemExit(f"infer-bench: {n} agents need as many sessions, and there are {len(tasks)}")
    if any("messages" not in t for t in tasks):
        raise SystemExit("infer-bench: fixed turns need claude-code or traces:SET sessions")
    picks, log, lock = [quarters(t, spec.seed) for t in tasks], [], threading.Lock()

    def make(task: dict, row: dict, visit: str = "") -> dict:
        ns = agent_replay.namespace(random.Random(f"{tag}:{task['task_id']}{visit}"))
        return {**body(spec, model, task, row, ns, thinking), **fields}

    for number, seats in enumerate(rounds(len(tasks), n, k, spec.seed)):
        with ThreadPoolExecutor(min(n, PRIMERS)) as pool:
            def prime(seat: tuple) -> str | None:
                task = tasks[seat[0]]
                return client.stream(url, {**make(task, task["rows"][picks[seat[0]][seat[1]] - 1]), "max_tokens": 1}, t0, key)["error"]
            if errors := [e for e in pool.map(prime, seats) if e]:
                if number == 0:
                    raise SystemExit(f"infer-bench: {len(errors)} of {n} agents could not start: {errors[0]}")
        left, over = [sum(s for _, _, s in seats)], threading.Event()

        def agent(i: int) -> None:
            j, quarter, scored = seats[i]  # noqa: B023  the threads end within the round
            row = picks[j][quarter]
            own = marked(tasks[j], row, hashlib.sha256(f"{tag}:{number}".encode()).hexdigest()[:8])  # noqa: B023

            def send(step: int, task: dict, r: dict, b: dict) -> None:
                counts = scored and step == 0
                rec = client.stream(url, b, t0, key, stop=None if counts else over)  # noqa: B023
                rec.update(item=r["turn_id"], agent=i, turn=number, step=step, task=task["task_id"], scored=counts,  # noqa: B023
                           target=min(r["target_output_tokens"], MAX_TOKENS))
                with lock:
                    log.append(rec)
                    left[0] -= counts  # noqa: B023
                    if left[0] <= 0:  # noqa: B023
                        over.set()  # noqa: B023
            if n > 1:
                r = tasks[j]["rows"][row - 1]
                send(-1, tasks[j], r, {**make(tasks[j], r), "max_tokens": random.Random(f"{spec.seed}:{number}:{i}").randint(1, STAGGER_TOKENS)})  # noqa: B023
            step = 0
            for r in own["rows"][row:]:
                if step and over.is_set():  # noqa: B023
                    return
                send(step, own, r, make(own, r))
                step += 1
            while not over.is_set():  # noqa: B023  the session is over: another one, from its start
                other = tasks[(j + step) % len(tasks)]
                for r in other["rows"]:
                    if over.is_set() or step > 1000:  # noqa: B023
                        return
                    send(step, other, r, make(other, r, f":{number}:{i}"))  # noqa: B023
                    step += 1

        threads = [threading.Thread(target=agent, args=(i,), daemon=True) for i in range(n)]
        for th in threads:
            th.start()
        for th in threads:
            th.join()
        if sum(bool(r["error"]) for r in log) > max(4, n):
            break  # a broken engine: the missing turns make the cell invalid
    return log


def finish(cell: Path, corpus: str, engine: str, url: str, before: dict | None, log: list[dict], n: int, expected: int) -> dict:
    after = speculation.snapshot(url, engine)
    log.sort(key=lambda r: (r["agent"], r["turn"], r.get("step", 0)))
    found = copying.streamed(log)
    with open(cell / "requests.jsonl", "w") as f:
        f.writelines(json.dumps(r) + "\n" for r in log)
    s = summarize(log, n)
    s["spec"] = speculation.cell(engine, before, after, log)  # over the unscored turns too: a server's counters do not tell them apart
    if found:
        s["copying"] = None if (why := copying.merged(log, s["spec"])) else copying.split(found, None)
        s.update({"copying_missing": why} if why else {})
    if s["requests"] < expected:
        s["invalid"] = [f"{s['requests']} of {expected} scored turns ran", *(s["invalid"] or [])]
    if corpus.startswith("traces:"):
        from evals.infer_bench import gather
        path, kind, band = gather.named(corpus)
        m = json.loads((path / "manifest.json").read_text())
        share = gather.shares([r for x in gather.picked(corpus) for r in x["rows"]])["copied"] if kind or band else m.get("copied")
        s.update(set=sessions.set_digest(corpus), kind=kind or m.get("kind", "all" if any("kind" in x for x in m.get("sessions", ())) else "mixed"),
                 lengths=f"{band[0] // 1024}k-{band[1] // 1024}k" if band else None, copied=share)
    return s
