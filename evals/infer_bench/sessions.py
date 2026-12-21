"""Multi-turn sessions: `sessions:S/N` dispatch over recorded agent conversations, and `record`, which turns a recording
proxy's traffic into such conversations.

Corpora: `agent` is agentperf-local's default replay (evals/agent_replay.py; 8 tasks, 168 turns, contexts to ~56K),
`recorded:<dir>` a replay directory `infer-bench record convert` wrote. A sessions cell keeps S conversations open with
at most N requests in flight, for the spec's duration (agent_replay.steady_level: each slot sends the next turn of the
conversation that has waited longest; conversations start at random turns, primed with the turn before, and one that
ends is replaced). Turns are replayed as recorded: each generates its recorded output length (`ignore_eos`) at
agentperf-local's sampling, so every engine does the same work. With S large enough the open contexts outgrow the
engine's cache; the cell reports the open context so S can be sized against the cache (the working-set sweep).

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
    return corpus == "agent" or corpus.startswith("recorded:")


def replay_dir(corpus: str) -> Path:
    from evals import datasets
    if corpus == "agent":
        datasets.ensure(datasets.AGENTPERF_FILES)
        return datasets.ROOT / "replay" / "agentperf-default-v1"
    path = Path(corpus.split(":", 1)[1]).expanduser()
    if not (path / "manifest-arm64.json").exists():
        raise SystemExit(f"infer-bench: {path} is not a replay directory (infer-bench record convert writes one)")
    return path


def parse(dispatch: str) -> tuple[int, int]:
    """S/N of `sessions:S/N`: S open conversations, at most N requests in flight."""
    try:
        s, n = dispatch.split(":", 1)[1].split("/")
        assert int(s) >= int(n) >= 1
        return int(s), int(n)
    except (ValueError, AssertionError, IndexError):
        raise SystemExit(f"infer-bench: dispatch {dispatch!r} is not sessions:S/N with S >= N >= 1") from None


def run_cell(url: str, model: str, spec, corpus: str, dispatch: str, cell: Path, seed: str) -> dict:
    from evals import agent_replay, efficiency
    s, n = parse(dispatch)
    from evals.infer_bench import hidden
    tasks = hidden.select([{**t, "id": t["task_id"]} for t in agent_replay.load_tasks(replay_dir(corpus))], spec.split,
                          hidden.key())
    if not tasks:
        raise SystemExit(f"infer-bench: corpus {corpus!r} has no {spec.split} conversations")
    a = types.SimpleNamespace(url=url, model=model, label=cell.name, tool_mode="recorded" if spec.tool_time else "none",
                              thinking=spec.thinking, tool_choice="none")
    before = efficiency.spec_counters(url)
    with open(cell / "turns.jsonl", "w") as log:
        level = agent_replay.steady_level(a, tasks, s, n, log, random.Random(seed), spec.duration or DEFAULT_DURATION)
    after = efficiency.spec_counters(url)
    turns = [json.loads(x) for x in (cell / "turns.jsonl").read_text().splitlines()]
    turns = [t for t in turns if t.get("kind") == "agent_turn" and "error" not in t and t.get("first")]
    ttft = [t["first"] - t["t0"] for t in turns]
    rates = [(t["completion_tokens"] - 1) / (t["last"] - t["first"]) for t in turns
             if (t.get("completion_tokens") or 0) > 1 and t["last"] > t["first"]]
    from evals.infer_bench import metrics
    return {"concurrency": n, "sessions": s, "requests": level["turns"], "window_s": round(level["wall_s"], 2),
            "steady_tps": round(level["aggregate_tok_s"], 2) if level["aggregate_tok_s"] else None,
            "per_request_tps_p50": round(statistics.median(rates), 2) if rates else None,
            "per_request_tps_p10": round(metrics.percentile(rates, 10), 2) if rates else None,
            "ttft_p50_s": round(statistics.median(ttft), 4) if ttft else None,
            "ttft_p99_s": round(metrics.percentile(ttft, 99), 4) if ttft else None,
            "output_tokens": level["output_tokens"], "prompt_tokens": level["prompt_tokens"],
            "cached_share": round(level["cache_share"], 4) if level["cache_share"] is not None else None,
            "open_context_p50": level["open_ctx_p50"], "tasks_finished": level["tasks"],
            "flagged": {"failed_turns": level["failed_turns"]} if level["failed_turns"] else {},
            "invalid": [f"{level['failed_turns']} turns failed"] if level["failed_turns"] else None,
            "spec": efficiency.spec_delta(before, after)}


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
