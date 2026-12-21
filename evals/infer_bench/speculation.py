"""Speculation counters per engine, in one shape, so every cell reports tau (accept_length) the same way.

An engine reports its counters one of two ways:
- server-wide and cumulative, read before and after a cell and diffed: Hibana (/get_server_info spec_stats),
  vLLM (Prometheus /metrics);
- per request, in the reply's final chunk: SGLang (`sglext.spec_tokens_details` when the request asks with
  `return_spec_tokens_details`), llama.cpp (`timings.draft_n`, `draft_n_accepted`, `predicted_n`).
Both become the same counts: draft tokens proposed and accepted, tokens emitted and request-rounds (one target
forward of one request). accept_length = emitted / request-rounds, the bonus token included; accept_rate =
accepted / proposed. An engine that reports neither gives None: the cell says "not exposed".

Engines are bench.SUITE's names; any other (openai, tensorfold, strata) is probed as Hibana is, which answers None
where /get_server_info has no spec_stats.
"""
from __future__ import annotations

import urllib.request

from evals import efficiency

KEYS = ("proposed", "accepted", "emitted", "req_rounds")


def rates(d: dict | None, source: str) -> dict | None:
    if not d:
        return None
    return {**d, "source": source, "accept_rate": d["accepted"] / d["proposed"] if d.get("proposed") else None,
            "accept_length": d["emitted"] / d["req_rounds"] if d.get("req_rounds") else None}


# ---------------------------------------------------------------- per-engine parsers

def parse_vllm(text: str) -> dict | None:
    """vLLM's Prometheus counters (names as of vLLM v0.35.0, vllm/benchmarks/serve.py reads the same), summed over
    label sets (one per engine core). Each draft is one request-round, so request-rounds = drafts and
    emitted = drafts + accepted: tau = 1 + accepted / drafts, as vLLM's own benchmark computes it."""
    names = {"vllm:spec_decode_num_drafts_total": "drafts", "vllm:spec_decode_num_draft_tokens_total": "proposed",
             "vllm:spec_decode_num_accepted_tokens_total": "accepted"}
    got: dict[str, float] = {}
    for line in text.splitlines():
        if not line.startswith("vllm:spec_decode"):
            continue
        name, _, value = line.rpartition(" ")
        key = names.get(name.split("{")[0].strip())
        if key:
            try:
                got[key] = got.get(key, 0.0) + float(value)
            except ValueError:
                pass
    if "drafts" not in got or "accepted" not in got:
        return None
    return {"proposed": int(got.get("proposed", 0)), "accepted": int(got["accepted"]),
            "emitted": int(got["drafts"] + got["accepted"]), "req_rounds": int(got["drafts"])}


def parse_sglang(sglext: dict | None) -> dict | None:
    """SGLang's per-request details (SpecTokensDetails, SGLang v1.0.0 entrypoints/openai/protocol.py), where
    spec_accept_length = completion_tokens / spec_verify_ct; a list (n > 1) is summed."""
    details = (sglext or {}).get("spec_tokens_details")
    if isinstance(details, dict):
        details = [details]
    if not details:
        return None
    rounds = sum(d.get("spec_verify_ct") or 0 for d in details)
    if not rounds:
        return None
    return {"proposed": sum(d.get("spec_num_proposed_drafts") or 0 for d in details),
            "accepted": sum(d.get("spec_num_correct_drafts") or 0 for d in details),
            "emitted": round(sum((d.get("spec_accept_length") or 0) * (d.get("spec_verify_ct") or 0) for d in details)),
            "req_rounds": rounds}


def parse_llamacpp(timings: dict | None) -> dict | None:
    """llama.cpp's per-response timings (tools/server/server-common.cpp at llama.cpp v1.2.0): draft_n and
    draft_n_accepted appear only when the slot drafted. Verify steps are not reported; every decode step emits one
    token of its own, so request-rounds = predicted_n - draft_n_accepted (steps that drafted nothing count too, as
    they cost a target forward)."""
    t = timings or {}
    if not t.get("draft_n") or t.get("predicted_n") is None:
        return None
    rounds = t["predicted_n"] - (t.get("draft_n_accepted") or 0)
    return {"proposed": t["draft_n"], "accepted": t.get("draft_n_accepted") or 0, "emitted": t["predicted_n"],
            "req_rounds": rounds} if rounds > 0 else None


def per_request(engine: str, rec: dict) -> dict | None:
    """One logged request's counters, from the fields client.stream keeps off the final chunk."""
    if engine == "sglang":
        return parse_sglang(rec.get("sglext"))
    if engine == "llama.cpp":
        return parse_llamacpp(rec.get("timings"))
    return None


# ---------------------------------------------------------------- reading an engine

def request_fields(engine: str) -> dict:
    """Fields a request carries so the engine reports its own counters in the reply."""
    return {"return_spec_tokens_details": True} if engine == "sglang" else {}


def snapshot(url: str, engine: str) -> dict | None:
    """The engine's cumulative server-wide counters, or None where it has none (per-request engines, no speculation)."""
    if engine == "vllm":
        try:
            with urllib.request.urlopen(url + "/metrics", timeout=10) as r:
                return parse_vllm(r.read().decode("utf-8", "replace"))
        except Exception:  # noqa: BLE001  no /metrics, or speculation off
            return None
    if engine in ("sglang", "llama.cpp"):
        return None
    return efficiency.spec_counters(url)


def cell(engine: str, before: dict | None, after: dict | None, recs: list[dict] = ()) -> dict | None:
    """Speculation over a cell: the diff of two snapshots, else the sum of its requests' own counters, else None."""
    if before and after:
        if "rounds" in after:  # Hibana's spec_stats: efficiency.spec_delta keeps its batched rounds and depth
            d = efficiency.spec_delta(before, after)
            return {**d, "source": "server", "req_rounds": d["emitted"] - d["accepted"]} if d else None
        return rates({k: after[k] - before[k] for k in KEYS}, "server")
    per = [p for r in recs if (p := per_request(engine, r))]
    if not per:
        return None
    return {**rates({k: sum(p[k] for p in per) for k in KEYS}, "request"), "requests": len(per)}


def describe(engine: str) -> str:
    return {"vllm": "Prometheus /metrics vllm:spec_decode_*", "sglang": "per request: sglext.spec_tokens_details",
            "llama.cpp": "per request: timings.draft_n, draft_n_accepted"}.get(engine, "/get_server_info spec_stats")

