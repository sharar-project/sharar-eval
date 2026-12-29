"""Anthropic Messages traffic (Claude Code speaks it) as OpenAI chat, so `record convert` replays it on any engine.

A request's system prompt becomes the system message; content blocks map as text -> text, tool_use -> an assistant
tool call (input as JSON arguments), tool_result -> a tool message answering its call, placed before the user's text
as OpenAI wants a tool message right after the call. Images are dropped, as the
engines replayed on are text-only, and thinking unless asked for (gather.py keeps it). Tools keep name, description and
input_schema (as parameters); server tools without a schema are dropped. Usage comes from the response: output_tokens (a stream's last message_delta), and the
prompt as input plus cache-read and cache-written tokens.
"""
from __future__ import annotations

import json


def text_of(content) -> str:
    if isinstance(content, str):
        return content
    return "".join(b.get("text", "") for b in content or [] if isinstance(b, dict) and b.get("type") == "text")


def to_chat(req: dict, thinking: bool = False) -> dict:
    """An Anthropic Messages request -> {model, messages, tools} in OpenAI chat form; `thinking` keeps the history's."""
    msgs = [{"role": "system", "content": text_of(req["system"])}] if req.get("system") else []
    for m in req.get("messages") or []:
        blocks = [{"type": "text", "text": m["content"]}] if isinstance(m.get("content"), str) else m.get("content") or []
        text = "".join(b.get("text", "") for b in blocks if b.get("type") == "text")
        if m.get("role") == "assistant":
            calls = [{"id": b.get("id"), "type": "function",
                      "function": {"name": b.get("name"), "arguments": json.dumps(b.get("input") or {})}}
                     for b in blocks if b.get("type") == "tool_use"]
            thought = "\n".join(b.get("thinking", "") for b in blocks if b.get("type") == "thinking") if thinking else ""
            msgs.append({"role": "assistant", "content": text, **({"reasoning_content": thought} if thought else {}),
                         **({"tool_calls": calls} if calls else {})})
            continue
        msgs += [{"role": "tool", "tool_call_id": b.get("tool_use_id"), "content": text_of(b.get("content"))}
                 for b in blocks if b.get("type") == "tool_result"]
        if text:
            msgs.append({"role": "user", "content": text})
    tools = [{"type": "function", "function": {"name": t["name"], "description": t.get("description", ""),
                                               "parameters": t["input_schema"]}}
             for t in req.get("tools") or [] if "input_schema" in t]
    return {"model": req.get("model"), "messages": msgs, "tools": tools}


def usage(raw: bytes) -> dict:
    """{prompt_tokens, completion_tokens} of a Messages response, streamed (SSE) or not."""
    from evals.agent_traffic import sse_events
    u: dict = {}
    if raw.lstrip().startswith(b"{"):
        u = json.loads(raw).get("usage") or {}
    for ev in sse_events(raw):
        if ev.get("type") == "message_start":
            u.update((ev.get("message") or {}).get("usage") or {})
        elif ev.get("type") == "message_delta":
            u.update({k: v for k, v in (ev.get("usage") or {}).items() if v is not None})  # cumulative counts
    prompt = sum(u.get(k) or 0 for k in ("input_tokens", "cache_read_input_tokens", "cache_creation_input_tokens"))
    return {"prompt_tokens": prompt, "completion_tokens": u.get("output_tokens") or 0}
