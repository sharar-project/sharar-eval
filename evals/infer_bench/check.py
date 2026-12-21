"""`infer-bench check`: the engine contract (docs/infer-bench.md#the-engine-contract) checked against a live server,
so a report can say "not exposed" instead of assuming a feature works.

    sharar-eval infer-bench check --url URL [--engine sglang] [--out contract.json]

Every request streams (the one required feature) and is greedy with thinking off unless the feature is about them.
Each feature is PASS, FAIL, NOT EXPOSED (the engine does not offer it: the fallback applies) or UNCHECKED (could not
be told either way, never counted as a pass):
  stream_usage   a streamed reply carries usage with integer token counts (evals/checks.py's check)
  thinking       off: no reasoning and no think tags (evals/checks.py's); on: reasoning comes back
  seed           two sampled requests (T 1.0) with one seed give the same reply, another seed a different one
  ignore_eos     64 completion tokens of a 64-token cap on "Say hi." (evals/checks.py's check)
  cache_flush    the engine registry's flush endpoint answers
  cached_tokens  after a flush, a repeated prompt reports prompt_tokens_details.cached_tokens > 0
  logprobs       logprobs with top_logprobs 5 give five alternatives per token
  speculation    the engine's speculation counters (evals/infer_bench/speculation.py) are readable
  prompt_tokens  the growth of prompt_tokens between two prompts matches the pinned tokenizer's count of the added
                 text (evals/long_context.DEFAULT_TOKENIZER) within 2% or 2 tokens; the difference cancels the
                 chat template, which differs per model
`infer-bench run` runs the cheap subset (CHEAP) into run.json.
"""
from __future__ import annotations

import json
import time
from functools import lru_cache

from evals import bench, checks
from evals.infer_bench import client, speculation

FALLBACK = {
    "stream_usage": "none: required", "thinking": "serve the default and label it",
    "seed": "pair anyway, with more noise", "ignore_eos": "skip fixed-work cells",
    "cache_flush": "a nonce per cell (every request opens with its own tag)",
    "cached_tokens": "infer from TTFT against a cold baseline", "logprobs": "skip L0",
    "speculation": "tau not exposed", "prompt_tokens": "count with the pinned tokenizer",
}
POEM = [{"role": "user", "content": "Write a four-line poem about the sea, with an unusual image in every line."}]
# a fixed passage of prose, long enough that a prefix cache keeps a block of it
PASSAGE = ("The harbour woke before the town did. Gulls worked the tide line, a ferry coughed twice and settled into "
           "its idle, and the fish market's shutters went up one by one along the quay. ") * 8
ADDED = ("Further along the coast the cliffs gave way to dunes, and the dunes to a long grey beach where nobody "
         "walked in winter except the man who counted birds for the county, notebook in a plastic bag.")


class StreamServer(checks.Server):
    """evals/checks.py's server, every request streamed: the contract's one required feature."""

    def chat(self, messages, max_tokens, stream=True, **extra):
        return super().chat(messages, max_tokens, True, **extra)


def stream(s: StreamServer, messages, max_tokens, **extra) -> dict:
    """One streamed request as client.stream records it (usage, logprobs, the engine's own fields)."""
    body = {"model": s.model, "messages": messages, "max_tokens": max_tokens, "temperature": 0,
            "chat_template_kwargs": {"enable_thinking": False}, **extra}
    rec = client.stream(s.url, body, time.monotonic(), s.api_key, timeout=checks.TIMEOUT)
    if rec["error"]:
        raise checks.BadReply(rec["error"])
    return rec


def thinking(s, engine):
    status, detail = checks.thinking_off(s)
    if status != "pass":
        return status, f"off: {detail}"
    r = s.chat([{"role": "user", "content": "What is 17 * 23? Think it through."}], 512,
               chat_template_kwargs={"enable_thinking": True})
    if r["reasoning"] or "</think>" in r["content"]:
        return "pass", "off: no reasoning; on: reasoning came back"
    return "unchecked", "off honoured; on gave no reasoning (a model that does not think, or the toggle ignored)"


def seed(s, engine):
    def reply(k):
        return s.chat(POEM, 48, temperature=1.0, top_p=1.0, seed=k)["content"]
    a, b, c = reply(1), reply(1), reply(2)
    if a != b:
        return "fail", "seed 1 twice gave different replies: the per-request seed is not honoured"
    if a == c:
        return "unchecked", "seeds 1 and 2 gave the same reply (sampling ignored, or a reply with no entropy)"
    return "pass", "seed 1 twice gave one reply, seed 2 another"


def cache_flush(s, engine):
    path = bench.SUITE["engines"][engine].get("flush")
    if not path:
        return "not exposed", f"the registry gives {engine} no flush endpoint"
    bench.flush(s.url, engine)
    return "pass", f"POST {path} answered"


def cached_tokens(s, engine):
    if bench.SUITE["engines"][engine].get("flush"):
        bench.flush(s.url, engine)
    msgs = [{"role": "user", "content": f"[check {time.time_ns()}] {PASSAGE}\nSummarise this in one line."}]
    first = stream(s, msgs, 8)
    usage = stream(s, msgs, 8)["usage"] or {}
    details = usage.get("prompt_tokens_details")
    if not isinstance(details, dict) or checks.tokens(details, "cached_tokens") is None:
        return "not exposed", "usage has no prompt_tokens_details.cached_tokens"
    n = details["cached_tokens"]
    if n <= 0:
        return "fail", f"cached_tokens 0 on the repeated {usage.get('prompt_tokens')}-token prompt"
    cold = ((first["usage"] or {}).get("prompt_tokens_details") or {}).get("cached_tokens")
    return "pass", f"cached_tokens {cold} cold, then {n} of {usage.get('prompt_tokens')} on the repeat"


def logprobs(s, engine):
    try:
        rec = stream(s, [{"role": "user", "content": "Name three rivers."}], 8, logprobs=True, top_logprobs=5)
    except checks.BadReply as exc:
        return "not exposed", f"the request with logprobs failed: {checks.short(exc, 100)}"
    lps = rec.get("logprobs") or []
    if not lps:
        return "not exposed", "no logprobs in the reply"
    tops = [len(x.get("top_logprobs") or []) for x in lps]
    if min(tops) < 5:
        return "fail", f"{len(lps)} tokens with logprobs, but as few as {min(tops)} of 5 top_logprobs"
    return "pass", f"{len(lps)} tokens, 5 top_logprobs each"


def spec_counters(s, engine):
    where = speculation.describe(engine)
    if speculation.snapshot(s.url, engine) is not None:
        return "pass", f"server-wide: {where}"
    if engine in ("sglang", "llama.cpp"):  # per-request engines: known only from a reply
        rec = stream(s, [{"role": "user", "content": "Count from 1 to 20."}], 64, **speculation.request_fields(engine))
        if p := speculation.per_request(engine, rec):
            return "pass", f"per request: tau {speculation.rates(p, 'request')['accept_length']:.2f} ({where})"
    return "not exposed", f"no counters at {where} (speculation off, or the engine does not report it)"


@lru_cache(maxsize=1)
def tokenizer():
    from tokenizers import Tokenizer

    from evals import long_context
    if not long_context.DEFAULT_TOKENIZER.exists():
        return None
    return Tokenizer.from_file(str(long_context.DEFAULT_TOKENIZER))


def count_tokens(text: str) -> int | None:
    tok = tokenizer()
    return None if tok is None else len(tok.encode(text, add_special_tokens=False).ids)


def prompt_tokens(s, engine):
    short, longer = PASSAGE, f"{PASSAGE} {ADDED}"
    a, b = count_tokens(short), count_tokens(longer)
    if a is None:
        return "unchecked", "the pinned tokenizer is missing: run `sharar-eval datasets fetch`"
    pa = checks.tokens(stream(s, [{"role": "user", "content": short}], 1)["usage"], "prompt_tokens")
    pb = checks.tokens(stream(s, [{"role": "user", "content": longer}], 1)["usage"], "prompt_tokens")
    if pa is None or pb is None:
        return "unchecked", "usage has no integer prompt_tokens"
    want, got = b - a, pb - pa
    if abs(got - want) > max(2, 0.02 * want):
        return "fail", f"the added text is {got} prompt tokens on the server, {want} in the pinned tokenizer"
    return "pass", f"the added text is {got} prompt tokens, {want} in the pinned tokenizer"


def stream_usage(s, engine):
    return checks.stream_usage(s)


def ignore_eos(s, engine):
    return checks.ignore_eos(s)


FEATURES = (stream_usage, thinking, seed, ignore_eos, cache_flush, cached_tokens, logprobs, spec_counters,
            prompt_tokens)
CHEAP = (stream_usage, cache_flush, cached_tokens, logprobs, spec_counters)
NAMES = {spec_counters: "speculation"}


def run(url: str, engine: str = "openai", model: str | None = None, api_key: str | None = None,
        features=FEATURES) -> dict:
    """{"model", "features": [{"feature", "status", "detail", "fallback"}]}; raises checks.CannotRun when /v1/models
    cannot be read. One feature's error is its fail, never the others'."""
    s = StreamServer(url, api_key)
    try:
        with s.open("/v1/models") as r:
            s.model = model or json.load(r)["data"][0]["id"]
    except Exception as exc:  # noqa: BLE001  nothing can be checked
        raise checks.CannotRun(f"{s.url}/v1/models: {checks.reason(exc)}") from None
    out = []
    for f in features:
        name = NAMES.get(f, f.__name__)
        try:
            status, detail = f(s, engine)
        except Exception as exc:  # noqa: BLE001
            status, detail = "fail", checks.reason(exc)
        out.append({"feature": name, "status": status, "detail": detail,
                    "fallback": FALLBACK[name] if status != "pass" else ""})
    return {"model": s.model, "engine": engine, "features": out}


def table(result: dict) -> str:
    rows = [f"{'feature':<14} {'result':<12} {'detail':<70} fallback"]
    rows += [f"{f['feature']:<14} {f['status'].upper():<12} {checks.short(f['detail'], 70):<70} {f['fallback']}"
             for f in result["features"]]
    return "\n".join(rows)


def cheap(url: str, engine: str, model: str, api_key: str | None) -> dict:
    """The cheap subset for run.json: feature -> status. Never raises: a run does not stop on its pre-flight."""
    try:
        return {f["feature"]: f["status"] for f in run(url, engine, model, api_key, CHEAP)["features"]}
    except checks.CannotRun as exc:
        return {"error": str(exc)}
