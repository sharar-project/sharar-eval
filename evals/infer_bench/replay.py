"""Send a load (spec.Load) from a set of sessions and summarize it as a point of a frontier.

After AgentX (InferenceX's agentic benchmark): recorded agent sessions replayed as a closed loop, each agent joining 25-75%
into a session and warmed up before anything counts. Unlike AgentX the text is real and the engine drafts for itself, so
the accepted length is measured, not assumed.

A turn is answered as the model would, stopping by itself: forcing the recorded length wrote about half the text past the
model's own stop (54% on Qwen3.8-Flash-Next, 42% on Muse), and a drafter is not measured on that. The work is still fixed:
- every run of a spec scores the same turns, and an agent that is done keeps sending unscored ones until the last one is,
  so an agent the engine starves makes the load longer instead of dropping out of it;
- a load is charged for the recorded replies: `work_s` = the seconds waited for first tokens + the recorded tokens x the
  seconds a token took after the first one, pooled over the scored turns.

Realistic: an agent works through whole sessions. After a turn it is silent for the seconds its tool took, or for a
person's: reading, thinking, typing. The model that played the user answered at once, so a person's pause is drawn from what
TraceLab measured (arXiv 2606.30560: Claude Code and Codex, 52 people; median 1.4 minutes, a tenth over 20.6), the same for a
turn in every run, and no pause passes the spec's cap. More agents than an engine can serve at once are then normal, and what
they leave in the cache competes for room.

Fixed: the same turns at any number of agents, without pauses, each from another session. The conversation up to the reply
before a turn is loaded into the cache by all agents first; then they start together, each with up to STAGGER_TOKENS of the turn
before, unscored, so that the scored ones do not all begin at once. What a turn adds to the cached text is marked with the
round's name, so no other round has loaded it.

The point:
- tok_s: N x the recorded tokens / (work_s + the pauses), the output rate over all agents;
- agent_tok_s: the speed the slowest tenth of the agents get over whole turns, from the request to the last token, thinking
  included. Waiting in a queue counts, but over all of an agent's turns, so that a short reply does not make its first
  token decide. No engine can shorten a pause, so work_s and this speed leave them out.
The time to the first token and `reply_ratio`, the tokens written over the recorded ones, are shown and decide nothing.
"""
from __future__ import annotations

import hashlib
import json
import math
import random
import statistics
import threading
import time
import zlib
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from evals import agent_replay
from evals.infer_bench import client, speculation
from evals.infer_bench.spec import Load, Spec

STAGGER_TOKENS = 512
MAX_TOKENS = 8192  # a reply's cap; a recorded length counts up to it
PRIMERS = 8  # primed at once: enough to fill the cache soon, few enough for an engine that queues little
PERSON = (84.0, 2.098)  # seconds a person takes: the median, and the spread of the logarithm that puts a tenth over 20.6 minutes
NEAR = 0.25  # a turn has the context asked for when its prompt is within this share of it
MIN_CHARS = 1.5  # characters a token, over a load: these replies hold 3 to 4
REPETITIVE = 0.10  # zlib's compressed over raw size: prose is about 0.35, code 0.25, a loop repeating a phrase under this
MAX_BROKEN = 0.10  # share of the scored replies that may repeat themselves


def percentile(values: list[float], q: float) -> float | None:
    """Nearest rank."""
    return sorted(values)[max(1, math.ceil(q / 100 * len(values))) - 1] if values else None


# ---------------------------------------------------------------- which turns

def pause(row: dict, spec: Spec) -> float:
    """Seconds of silence after a turn. A session's last one is followed by a person's: the next piece of work."""
    if row.get("then") == "tool":
        return min(row["tool_seconds"], spec.pause_cap)
    median, spread = PERSON
    return min(median * math.exp(random.Random(f"{spec.seed}:{row['turn_id']}:pause").gauss(0, spread)), spec.pause_cap)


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
    for q in range(4):
        low, high = q * at[-1] / 4, (q + 1) * at[-1] / 4
        inside = [i for i in range(1, len(at)) if low < at[i] <= high]
        out.append(rng.choice(inside) if inside else min(range(1, len(at)), key=lambda i: abs(at[i] - (low + high) / 2)))
    return out


def nearest(task: dict, tokens: int) -> int | None:
    """The row whose prompt is nearest to `tokens`, None when none is within NEAR of it."""
    off = lambda i: abs(task["rows"][i]["recorded_prompt_tokens"] - tokens)  # noqa: E731
    best = min(range(1, len(task["rows"])), key=off, default=None)
    return best if best is not None and off(best) <= NEAR * tokens else None


def chosen(tasks: list[dict], load: Load, seed: int) -> list[tuple[dict, list[int]]]:
    """A fixed load's sessions, as evenly from the kinds and lengths as the set allows, and four rows to score of each (all the
    same where the context is given)."""
    if load.context:
        fit = [(t, [i] * 4) for t in tasks if (i := nearest(t, load.context * 1024))]
    else:
        fit = [(t, quarters(t, seed)) for t in tasks if t["kind"] == load.kind and len(t["rows"]) > 1
               and load.lengths[0] * 1024 <= t["target_tokens"] <= load.lengths[1] * 1024]
    random.Random(f"{seed}:sessions").shuffle(fit)
    seen: dict[tuple, int] = {}
    order = []
    for x in fit:
        key = x[0]["kind"], x[0]["target_tokens"]
        seen[key] = seen.get(key, 0) + 1
        order.append(seen[key])
    fit = [x for _, x in sorted(zip(order, fit), key=lambda p: p[0])][:load.sessions]
    if load.agents > len(fit):
        raise SystemExit(f"infer-bench: {load.name}: {load.agents} at once need as many sessions, and the set has {len(fit)} for it")
    return fit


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


# ---------------------------------------------------------------- the point

def tokens(rec: dict) -> int:
    return (rec["usage"] or {}).get("completion_tokens") or len(rec["chunks"])


def timing(r: dict) -> dict:
    """What a scored turn adds to the charge: the wait for its first token, the seconds and tokens after it (to the end
    of the request: an engine may send a whole tool call last), and the tokens it is charged for."""
    first = r["chunks"][0][0]
    return {"wait": first - r["sent"], "decode": r["done"] - first, "tokens": tokens(r) - 1, "target": r["target"]}


def work(ts: list[dict]) -> float | None:
    """Seconds the recorded replies would have taken at the load's waits and its pooled rate."""
    n = sum(t["tokens"] for t in ts)
    return sum(t["wait"] for t in ts) + sum(t["target"] for t in ts) * sum(t["decode"] for t in ts) / n if n > 0 else None


def agent_speeds(good: list[dict]) -> list[float]:
    """Each agent's tokens a second over its whole turns; with fixed turns, where agents take the sessions in turn, each session's."""
    by: dict = {}
    for r in good:
        by.setdefault(r["task"] if "step" in r else r["agent"], []).append(timing(r))
    return [sum(t["target"] for t in ts) / s for ts in by.values() if (s := work(ts))]


def repeats(rec: dict) -> bool:
    """A reply caught in a loop: speculation drafts it easily, so broken output is fast."""
    text = (rec["reasoning"] + rec["text"]).encode()
    return len(text) >= 400 and len(zlib.compress(text)) < REPETITIVE * len(text)


def summarize(recs: list[dict], n: int, expected: int) -> dict:
    """A load's point from its log; `scored` marks the turns that count."""
    scored = [r for r in recs if r["scored"]]
    good = [r for r in scored if not r["error"] and r["chunks"] and tokens(r)]
    ts = [timing(r) for r in good]
    seconds, target, out = work(ts), sum(t["target"] for t in ts), sum(tokens(r) for r in good)
    usage = [r["usage"] or {} for r in good]
    prompt = sum(u.get("prompt_tokens") or 0 for u in usage)
    cached = [c for u in usage if (c := (u.get("prompt_tokens_details") or {}).get("cached_tokens")) is not None]
    chars = sum(c for r in good for _, c in r["chunks"])
    reasons = [f"{len(scored)} of {expected} scored turns ran"] if len(scored) < expected else []
    if failed := len(scored) - len(good):
        reasons.append(f"{failed} of {len(scored)} scored turns failed: " + next((r["error"] for r in scored if r["error"]), "an empty reply"))
    if chars < MIN_CHARS * out:  # a token count is the engine's own word
        reasons.append(f"{chars} characters for {out} reported tokens")
    if (broken := sum(map(repeats, good))) > MAX_BROKEN * len(scored):
        reasons.append(f"{broken} of {len(scored)} replies repeat themselves")
    r3 = lambda v: None if v is None else round(v, 3)  # noqa: E731
    waits = [t["wait"] for t in ts]
    return {"agents": n, "turns": len(scored), "unscored": len(recs) - len(scored),
            "window_s": r3(max(r["done"] for r in good) - min(r["sent"] for r in good)) if good else None, "work_s": r3(seconds),
            "tok_s": r3(n * target / (seconds + sum(r.get("pause", 0) for r in good))) if seconds else None,
            "agent_tok_s": r3(percentile(agent_speeds(good), 10)),
            "decode_tok_s": r3(sum(t["tokens"] for t in ts) / d) if (d := sum(t["decode"] for t in ts)) else None,
            "ttft_p50_s": r3(statistics.median(waits)) if waits else None, "ttft_p90_s": r3(percentile(waits, 90)),
            "output_tokens": out, "reply_ratio": r3(out / target) if target else None, "prompt_tokens": prompt,
            "cached_share": r3(sum(cached) / prompt) if cached and prompt else None,
            "capped": sum(r["finish"] == "length" for r in good), "repetitive": broken, "invalid": reasons or None}


# ---------------------------------------------------------------- sending

class Sender:
    """One load on one server: builds the requests and keeps the log."""

    def __init__(self, url: str, key: str | None, model: str, spec: Spec, load: Load, tag: str, engine: str):
        self.url, self.key, self.model, self.spec, self.load, self.tag = url, key, model, spec, load, tag
        self.fields = {**speculation.request_fields(engine), **spec.extra}
        self.t0, self.lock, self.log = time.monotonic(), threading.Lock(), []

    def body(self, task: dict, row: dict, name: str) -> dict:
        """`name` opens the prompt with digits of its own, so that nothing sent under another name is found in the cache."""
        ns = agent_replay.namespace(random.Random(f"{self.tag}:{name}"))
        temperature, top_p, top_k = self.spec.sampling
        b = {"model": self.model, "messages": agent_replay.isolate(row.get("messages") or task["messages"][:row["upto"]], ns),
             "max_tokens": MAX_TOKENS, "temperature": temperature, "top_p": top_p, "top_k": top_k,
             "seed": int.from_bytes(hashlib.sha256(f"{self.spec.seed}:{row['turn_id']}".encode()).digest()[:4], "big")}
        if self.spec.thinking != "server":
            b["chat_template_kwargs"] = {"enable_thinking": self.spec.thinking == "on"}
        if task["tools"]:
            b["tools"] = task["tools"]
        return {**b, **self.fields}

    def stream(self, body: dict, stop=None) -> dict:
        return client.stream(self.url, body, self.t0, self.key, stop=stop)

    def prime(self, bodies: list[dict]) -> None:
        """Load the prompts into the cache."""
        with ThreadPoolExecutor(min(len(bodies), PRIMERS)) as pool:
            if errors := [r["error"] for r in pool.map(lambda b: self.stream({**b, "max_tokens": 1}), bodies) if r["error"]]:
                raise SystemExit(f"infer-bench: {self.load.name}: {len(errors)} of {len(bodies)} agents could not start: {errors[0]}")

    def add(self, rec: dict, task: dict, row: dict, **more) -> None:
        rec.update(item=row["turn_id"], task=task["task_id"], kind=task["kind"], length=task["target_tokens"],
                   target=min(row["target_output_tokens"], MAX_TOKENS), **more)
        self.log.append(rec)

    def broken(self) -> bool:
        """A broken engine answers at once: do not hammer it to the end of the sessions."""
        return sum(bool(r["error"]) for r in self.log) > max(4, self.load.agents)

    def together(self, agent) -> None:
        threads = [threading.Thread(target=agent, args=(i,), daemon=True) for i in range(self.load.agents)]
        for t in threads:
            t.start()
        for t in threads:
            t.join()

    def realistic(self, tasks: list[dict]) -> int:
        n, each, seed = self.load.agents, self.load.turns, self.spec.seed
        plans = [turns_of(tasks, i, seed) for i in range(n)]
        joined = [next(p) for p in plans]
        self.prime([self.body(task, row, f"{i}:{visit}") for i, (visit, task, row) in enumerate(joined)])
        left, over = [n * each], threading.Event()

        def agent(i: int) -> None:
            over.wait(pause(joined[i][2], self.spec) * random.Random(f"{seed}:{i}:joins").random())  # somewhere within a pause
            for k, (visit, task, row) in enumerate(plans[i], -1):  # its first turn warms up
                if over.is_set():
                    return
                r, quiet = self.stream(self.body(task, row, f"{i}:{visit}")), pause(row, self.spec)
                with self.lock:
                    self.add(r, task, row, agent=i, turn=k, scored=0 <= k < each, pause=round(quiet, 2))
                    left[0] -= r["scored"]
                    if left[0] <= 0 or self.broken():
                        over.set()
                over.wait(quiet)
        self.together(agent)
        return n * each

    def fixed(self, tasks: list[dict]) -> int:
        picks, n = chosen(tasks, self.load, self.spec.seed), self.load.agents
        for number, seats in enumerate(rounds(len(picks), n, self.load.turns, self.spec.seed)):
            self.round(number, [(*picks[j], quarter, scored) for j, quarter, scored in seats], [t for t, _ in picks])
            if self.broken():
                break  # the missing turns make the load invalid
        return self.load.turns * len(picks)

    def round(self, number: int, seats: list[tuple], tasks: list[dict]) -> None:
        before = [(task, task["rows"][rows[quarter] - 1]) for task, rows, quarter, _ in seats]
        self.prime([self.body(task, row, task["task_id"]) for task, row in before])
        left, over = [sum(scored for *_, scored in seats)], threading.Event()
        mark = hashlib.sha256(f"{self.tag}:{number}".encode()).hexdigest()[:8]

        def agent(i: int) -> None:
            task, rows, quarter, scored = seats[i]
            at = rows[quarter]

            def send(step: int, task: dict, row: dict, name: str, **more) -> None:
                counts = scored and step == 0
                rec = self.stream({**self.body(task, row, name), **more}, stop=None if counts else over)
                with self.lock:
                    self.add(rec, task, row, agent=i, turn=number, step=step, scored=counts)
                    left[0] -= counts
                    if left[0] <= 0:
                        over.set()
            if len(seats) > 1:
                send(-1, *before[i], task["task_id"], max_tokens=random.Random(f"{self.spec.seed}:{number}:{i}").randint(1, STAGGER_TOKENS))
            step = 0
            for row in task["rows"][at:]:
                if step and over.is_set():
                    return
                send(step, marked(task, at, mark), row, task["task_id"])
                step += 1
            while not over.is_set():  # the session is over: another one, from its start
                other = tasks[(tasks.index(task) + step) % len(tasks)]
                for row in other["rows"]:
                    if over.is_set() or step > 1000:
                        return
                    send(step, other, row, f"{other['task_id']}:{number}:{i}")
                    step += 1
        self.together(agent)


def run(url: str, key: str | None, model: str, spec: Spec, load: Load, tasks: list[dict], out: Path, tag: str, engine: str) -> dict:
    """Send the load, write its log to `out`/requests.jsonl and return its point."""
    s = Sender(url, key, model, spec, load, tag, engine)
    before = speculation.snapshot(url, engine)
    expected = s.fixed(tasks) if load.sessions else s.realistic(tasks)
    after = speculation.snapshot(url, engine)
    s.log.sort(key=lambda r: (r["agent"], r["turn"], r.get("step", 0)))
    (out / "requests.jsonl").write_text("".join(json.dumps(r) + "\n" for r in s.log))
    # over the unscored turns too: a server's counters do not tell them apart
    return {"group": load.group, **summarize(s.log, load.agents, expected), "speculation": speculation.cell(engine, before, after, s.log)}
