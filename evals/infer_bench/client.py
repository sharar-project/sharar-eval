"""One streamed chat request, recorded for the log: when it was sent, every content chunk's arrival time and length,
the text (reply and reasoning apart), the tool calls (deltas joined per index, only when there are some), usage, finish
reason, or the error. Where the engine sends them: its own per-request speculation counters (SGLang's `sglext`,
llama.cpp's `timings`; evals/infer_bench/speculation.py) and, when the request asked, the logprobs of every token (L0) or
the token ids of the prompt and of every chunk (vLLM's `return_token_ids`; copying.streamed takes them out again)."""
from __future__ import annotations

import json
import time
import urllib.request
from array import array


def stream(url: str, body: dict, t0: float, key: str | None = None, timeout: float = 3600, stop=None) -> dict:
    """Times are seconds since t0 (time.monotonic()), so a cell's requests share one clock. Once `stop` (an Event) is set the
    connection is closed at the next chunk."""
    headers = {"Content-Type": "application/json"}
    if key:
        headers["Authorization"] = f"Bearer {key}"
    body = {**body, "stream": True, "stream_options": {"include_usage": True}}
    rec = {"sent": round(time.monotonic() - t0, 6), "chunks": [], "text": "", "reasoning": "", "usage": None,
           "finish": None, "error": None}
    text, reasoning, calls = [], [], {}
    try:
        req = urllib.request.Request(url + "/v1/chat/completions", json.dumps(body).encode(), headers)
        with urllib.request.urlopen(req, timeout=timeout) as r:
            for raw in r:
                if stop is not None and stop.is_set():
                    break
                line = raw.decode().strip()
                if not line.startswith("data:") or line == "data: [DONE]":
                    continue
                chunk = json.loads(line[5:])
                if chunk.get("usage"):
                    rec["usage"] = chunk["usage"]
                for k in ("sglext", "timings"):
                    if chunk.get(k):
                        rec[k] = chunk[k]
                if chunk.get("prompt_token_ids"):
                    rec["prompt_ids"] = array("I", chunk["prompt_token_ids"])
                for choice in chunk.get("choices") or []:
                    delta = choice.get("delta") or {}
                    content = delta.get("content") or ""
                    thought = delta.get("reasoning_content") or delta.get("reasoning") or ""
                    called = 0
                    for tc in delta.get("tool_calls") or []:
                        c = calls.setdefault(tc.get("index", 0), {"name": None, "arguments": ""})
                        f = tc.get("function") or {}
                        c["name"] = c["name"] or f.get("name")
                        c["arguments"] += f.get("arguments") or ""
                        called += len(f.get("name") or "") + len(f.get("arguments") or "")
                    if content or thought or called:
                        rec["chunks"].append([round(time.monotonic() - t0, 6), len(content) + len(thought) + called])
                        text.append(content)
                        reasoning.append(thought)
                    if ids := choice.get("token_ids"):
                        rec.setdefault("rounds", []).append(len(ids))
                        rec.setdefault("output_ids", array("I")).extend(ids)
                        if thought:
                            rec["thought_tokens"] = len(rec["output_ids"])
                    rec["finish"] = choice.get("finish_reason") or rec["finish"]
                    if body.get("logprobs") and (choice.get("logprobs") or {}).get("content"):
                        rec.setdefault("logprobs", []).extend(choice["logprobs"]["content"])
    except Exception as exc:  # noqa: BLE001  recorded, never raised: one failed request must not stop the cell
        rec["error"] = f"{type(exc).__name__}: {exc}"[:500]
    rec["done"] = round(time.monotonic() - t0, 6)
    rec["text"], rec["reasoning"] = "".join(text), "".join(reasoning)
    if calls:
        rec["tool_calls"] = [calls[i] for i in sorted(calls)]
    return rec
