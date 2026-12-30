"""Multi-turn sessions: `sessions:S/N` dispatch over recorded agent conversations, and `record`, which turns a recording
proxy's traffic into such conversations.

Corpora: `agent` is agentperf-local's default replay (evals/agent_replay.py; 8 tasks, 168 turns, contexts to ~56K),
`recorded:<dir>` a replay directory `infer-bench record convert` wrote. A sessions cell keeps S conversations open with
at most N requests in flight, for the spec's duration (agent_replay.steady_level: each slot sends the next turn of the
conversation that has waited longest; conversations start at random turns, primed with the turn before, and one that
ends is replaced). Turns are replayed as recorded: each generates its recorded output length (`ignore_eos`) at
agentperf-local's sampling, so every engine does the same work. With S large enough the open contexts outgrow the
engine's cache; the cell reports the open context. `sessions:Fx/N` sizes S against the cache (the working-set sweep):
S = F x the engine's KV capacity in tokens (`--cache-tokens`, else what the engine reports: SGLang's
max_total_num_tokens, Hibana's kv_pages at one token a page) over the replay's mean open context per conversation (a
turn's recorded prompt plus output, averaged over each task's turns, then over tasks, as conversations start at random
turns of the tasks in turn), at least N. cell.json records S, the capacity and the mean.

The cache report (cache_report()): the cached share, tokens recomputed, and TTFT p50/p99 by the conversation's turn
index in buckets. A turn's reusable prefix is the prompt of its conversation's previous request in the cell (a measured
turn or the primer), capped at its own prompt: the replay sends the recorded history, not the engine's reply, so the
previous reply is new text and only the previous prompt could have been cached. Tokens recomputed are the reusable
prefix minus the cached tokens, floored at 0, summed over turns that report cached tokens; a conversation's first turn
in the cell has nothing reusable. The recomputed share is that sum over the reusable sum.

Recording: run an agent against `sharar-eval agent-traffic proxy --upstream URL --out REC [--engine E]` (OpenAI chat
completions, or Anthropic Messages as Claude Code sends them, converted by evals/infer_bench/anthropic.py), then
`infer-bench record convert REC --out REPLAY`. Requests are grouped into conversations by their first two messages
(system prompt and task); within one, the requests in time order are its turns. Each turn keeps its messages, tools,
the output length the server reported and the time until the agent's next request (the tool time). The manifest keeps
what served the recording (the proxy's serving.json) and the models the agent asked for.
"""
from __future__ import annotations

import gzip
import hashlib
import json
import random
import statistics
import types
from pathlib import Path

DEFAULT_DURATION = 300


def is_session_corpus(corpus: str) -> bool:
    return corpus in ("agent", "claude-code") or corpus.startswith(("recorded:", "traces:"))


def replay_dir(corpus: str) -> Path:
    from evals import datasets
    if corpus == "claude-code" or corpus.startswith("traces:"):
        raise SystemExit(f"infer-bench: {corpus} sessions are replayed by agents:N/T")
    if corpus == "agent":
        datasets.ensure(datasets.AGENTPERF_FILES)
        return datasets.ROOT / "replay" / "agentperf-default-v1"
    path = Path(corpus.split(":", 1)[1]).expanduser()
    if not (path / "manifest-arm64.json").exists():
        raise SystemExit(f"infer-bench: {path} is not a replay directory (infer-bench record convert writes one)")
    return path


def set_digest(corpus: str) -> str:
    """What `traces:SET` held, for the cell: the spec only names the directory."""
    from evals.infer_bench import gather
    return json.loads((gather.named(corpus)[0] / "manifest.json").read_text())["sha256"]


def parse(dispatch: str) -> tuple[int | float, int]:
    """S/N of `sessions:S/N`: S open conversations, at most N requests in flight. S written "Fx" comes back as the
    float F, the multiple of the engine's cache capacity that size() turns into S when the cell runs."""
    try:
        s, n = dispatch.split(":", 1)[1].split("/")
        if s.endswith("x"):
            assert float(s[:-1]) > 0 and int(n) >= 1
            return float(s[:-1]), int(n)
        assert int(s) >= int(n) >= 1
        return int(s), int(n)
    except (ValueError, AssertionError, IndexError):
        raise SystemExit(f"infer-bench: dispatch {dispatch!r} is not sessions:S/N with S >= N >= 1, "
                         "or sessions:Fx/N (F times the cache capacity)") from None


def capacity(info) -> int | None:
    """The engine's KV capacity in tokens, where its self-description gives it."""
    if not isinstance(info, dict):
        return None
    if info.get("max_total_num_tokens"):  # SGLang
        return int(info["max_total_num_tokens"])
    if info.get("engine") == "hibana" and info.get("kv_pages"):  # Hibana's KV pool holds one token a page
        return int(info["kv_pages"])
    return None


def size(factor: float, cache_tokens: int, tasks: list[dict], n: int) -> tuple[int, float]:
    """S for open contexts totalling `factor` x the cache, and the mean open context per conversation it used."""
    per_task = [statistics.mean(r["recorded_prompt_tokens"] + r["target_output_tokens"] for r in t["rows"]) for t in tasks]
    mean_open = statistics.mean(per_task)
    return max(n, round(factor * cache_tokens / mean_open)), round(mean_open, 1)


BUCKETS = ("0", "1-3", "4-7", "8-15", "16-31", "32+")  # conversation turn index; later turns hold longer contexts


def bucket(turn: int) -> str:
    return next(b for b in reversed(BUCKETS) if turn >= int(b.split("-")[0].rstrip("+")))


def cache_report(records: list[dict]) -> dict:
    """Tokens recomputed and the per-turn TTFT curve from a sessions cell's turns.jsonl records (module docstring)."""
    from evals.infer_bench import metrics
    prev: dict[int, int] = {}
    reusable = recomputed = 0
    exposed = False
    by_bucket: dict[str, list[dict]] = {}
    for r in sorted(records, key=lambda r: r.get("t0") or 0):
        if r.get("kind") not in ("agent_prime", "agent_turn") or "error" in r:
            continue
        conv = r["conv"] if r["kind"] == "agent_prime" else r["copy"]
        prompt = r.get("prompt_tokens") or 0
        if r["kind"] == "agent_turn" and r.get("first"):
            if r.get("cached_tokens") is not None:
                exposed = True
                reuse = min(prev.get(conv, 0), prompt)
                reusable += reuse
                recomputed += max(0, reuse - r["cached_tokens"])
            by_bucket.setdefault(bucket(r["turn"]), []).append(r)
        prev[conv] = prompt
    curves = {}
    for key, ts in by_bucket.items():
        ttft = [t["first"] - t["t0"] for t in ts]
        prompt = sum(t.get("prompt_tokens") or 0 for t in ts)
        cached = [t["cached_tokens"] for t in ts if t.get("cached_tokens") is not None]
        curves[key] = {"n": len(ts), "ttft_p50_s": round(statistics.median(ttft), 4),
                       "ttft_p99_s": round(metrics.percentile(ttft, 99), 4),
                       "cached_share": round(sum(cached) / prompt, 4) if cached and prompt else None}
    return {"recomputed_tokens": recomputed if exposed else None, "reusable_tokens": reusable if exposed else None,
            "recomputed_share": round(recomputed / reusable, 4) if exposed and reusable else None,
            "by_turn": {k: curves[k] for k in BUCKETS if k in curves}}


def run_cell(url: str, model: str, spec, corpus: str, dispatch: str, cell: Path, seed: str,
             cache_tokens: int | None = None, engine: str = "hibana") -> dict:
    from evals import agent_replay
    from evals.infer_bench import speculation
    s, n = parse(dispatch)
    from evals.infer_bench import hidden
    tasks = hidden.select([{**t, "id": t["task_id"]} for t in agent_replay.load_tasks(replay_dir(corpus))], spec.split,
                          hidden.key(), f"{corpus} sessions")
    if not tasks:
        raise SystemExit(f"infer-bench: corpus {corpus!r} has no {spec.split} conversations")
    sized = None
    if isinstance(s, float):
        if not cache_tokens:
            raise SystemExit(f"infer-bench: {dispatch} needs the cache capacity: give --cache-tokens N "
                             "(the engine does not report it)")
        factor = s
        s, mean_open = size(factor, cache_tokens, tasks, n)
        sized = {"factor": factor, "cache_tokens": cache_tokens, "mean_open_context": mean_open}
    a = types.SimpleNamespace(url=url, model=model, label=cell.name, tool_mode="recorded" if spec.tool_time else "none",
                              thinking=spec.thinking, tool_choice="none")
    before = speculation.snapshot(url, engine)
    with open(cell / "turns.jsonl", "w") as log:
        level = agent_replay.steady_level(a, tasks, s, n, log, random.Random(seed), spec.duration or DEFAULT_DURATION)
    after = speculation.snapshot(url, engine)
    records = [json.loads(x) for x in (cell / "turns.jsonl").read_text().splitlines()]
    turns = [t for t in records if t.get("kind") == "agent_turn" and "error" not in t and t.get("first")]
    ttft = [t["first"] - t["t0"] for t in turns]
    rates = [(t["completion_tokens"] - 1) / (t["last"] - t["first"]) for t in turns
             if (t.get("completion_tokens") or 0) > 1 and t["last"] > t["first"]]
    from evals.infer_bench import metrics
    return {"concurrency": n, "sessions": s, **({"sized": sized} if sized else {}), "requests": level["turns"], "window_s": round(level["wall_s"], 2),
            "steady_tps": round(level["aggregate_tok_s"], 2) if level["aggregate_tok_s"] else None,
            "per_request_tps_p50": round(statistics.median(rates), 2) if rates else None,
            "per_request_tps_p10": round(metrics.percentile(rates, 10), 2) if rates else None,
            "ttft_p50_s": round(statistics.median(ttft), 4) if ttft else None,
            "ttft_p99_s": round(metrics.percentile(ttft, 99), 4) if ttft else None,
            "output_tokens": level["output_tokens"], "prompt_tokens": level["prompt_tokens"],
            "cached_share": round(level["cache_share"], 4) if level["cache_share"] is not None else None,
            "open_context_p50": level["open_ctx_p50"], "tasks_finished": level["tasks"], **cache_report(records),
            "flagged": {"failed_turns": level["failed_turns"]} if level["failed_turns"] else {},
            "invalid": [f"{level['failed_turns']} turns failed"] if level["failed_turns"] else None,
            # server-wide counters only: agent_replay keeps no reply fields, so SGLang and llama.cpp are "not exposed"
            "spec": speculation.cell(engine, before, after)}


# ---------------------------------------------------------------- record

def sse_usage(raw: bytes) -> dict:
    usage = {}
    for line in raw.splitlines():
        if line.startswith(b"data:") and line[5:].strip() not in (b"", b"[DONE]"):
            try:
                usage = json.loads(line[5:]).get("usage") or usage
            except json.JSONDecodeError:
                pass
    if not usage and raw.lstrip().startswith(b"{"):
        try:
            usage = json.loads(raw).get("usage") or {}
        except json.JSONDecodeError:
            pass
    return usage


def convert(recordings: list[Path], out: Path) -> dict:
    """Proxy recordings (index.jsonl, <seq>.req.json.gz, <seq>.resp.gz) -> an agentperf-format replay directory."""
    from evals.infer_bench import anthropic
    convs: dict[str, list[dict]] = {}
    skipped, formats, serving = 0, {"openai": 0, "anthropic": 0}, []
    for rec_dir in recordings:
        serving += [{"recording": str(p.parent), **json.loads(p.read_text())} for p in sorted(rec_dir.rglob("serving.json"))]
        for idx in sorted(rec_dir.rglob("index.jsonl")):
            for line in idx.read_text().splitlines():
                r = json.loads(line)
                path = str(r.get("path", "")).split("?")[0]
                if r.get("seq") is None or r.get("status") != 200 or not path.endswith(("/chat/completions", "/v1/messages")):
                    skipped += 1
                    continue
                req = json.loads(gzip.decompress((idx.parent / f"{r['seq']:06d}.req.json.gz").read_bytes()))
                raw = gzip.decompress((idx.parent / f"{r['seq']:06d}.resp.gz").read_bytes())
                kind = "anthropic" if path.endswith("/v1/messages") else "openai"
                req, usage = (anthropic.to_chat(req), anthropic.usage(raw)) if kind == "anthropic" else (req, sse_usage(raw))
                msgs = req.get("messages") or []
                if not msgs or not usage.get("completion_tokens"):
                    skipped += 1
                    continue
                formats[kind] += 1
                key = hashlib.sha256(json.dumps(msgs[:2], sort_keys=True).encode()).hexdigest()[:12]
                convs.setdefault(key, []).append({"t0": r["t0"], "t_end": r.get("t_end"), "req": req, "usage": usage})
    (out / "traces").mkdir(parents=True, exist_ok=True)
    tasks = []
    for key, turns in sorted(convs.items()):
        turns.sort(key=lambda t: t["t0"])
        rows = []
        for i, t in enumerate(turns):
            tool_ms = 1000 * max(0.0, turns[i + 1]["t0"] - t["t_end"]) if i + 1 < len(turns) and t["t_end"] else 0.0
            rows.append({"version": 1, "turn_id": f"{key}:{i:04d}", "task_id": key, "conversation_id": key,
                         "conversation_idx": i, "messages": t["req"]["messages"], "tools": t["req"].get("tools") or [],
                         "simulated_tool_delay_ms_after": round(tool_ms, 3),
                         "target_output_tokens": t["usage"]["completion_tokens"],
                         "recorded_prompt_tokens": t["usage"].get("prompt_tokens") or 0,
                         "recorded_completion_tokens": t["usage"]["completion_tokens"]})
        (out / "traces" / f"{key}.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
        tasks.append({"task_id": key, "trace": f"traces/{key}.jsonl", "model_calls": len(rows),
                      "first_model": turns[0]["req"].get("model")})
    manifest = {"name": "infer-bench recording", "mode": "single_user_agentic_replay", "version": 1,
                "sources": [str(p) for p in recordings], "formats": formats, "serving": serving,
                "models": sorted({t["first_model"] for t in tasks if t["first_model"]}), "tasks": tasks}
    (out / "manifest-arm64.json").write_text(json.dumps(manifest, indent=1) + "\n")
    return {"conversations": len(tasks), "turns": sum(t["model_calls"] for t in tasks), "skipped": skipped}
