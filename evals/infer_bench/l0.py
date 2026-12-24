"""L0: distribution distance between two servers over HTTP, from `top_logprobs`, per domain. Minutes to run; it
locates damage a lossy option does and decides nothing alone (docs/infer-bench.md#accuracy-levels).

    sharar-eval infer-bench l0 --url BASE --cand-url CAND [--top-logprobs 5] [--max-tokens 128]
    sharar-eval infer-bench l0 --runs RUN_BASE RUN_CAND        # two runs of one spec recorded with --logprobs K

Live, the frozen prompt set is evals/speed/decode.py's prompts (chat, prose, code, math; 8 each, untagged), greedy with
thinking off, sent to both servers. From runs, the logged replies of the cells both runs have, paired by request.

What HTTP allows, and the approximations it forces:
- No teacher forcing: a chat API cannot score the base's tokens under the candidate. Each server generates its own
  greedy reply, and positions are compared only while the two replies agree, up to and including the first token
  where they differ (the last position both distributions condition on the same prefix).
- KL(base || cand) on the base's top-K support: both distributions renormalized over the base's K tokens; a token
  missing from the candidate's top K gets the candidate's smallest top-K logprob (an upper bound on its probability,
  so the KL there is an underestimate). Tokens are matched by their text.
- Argmax agreement: the most likely token of each server's top K is the same.
An engine without logprobs (Hibana's OpenAI routes have none) gives "not exposed".
"""
from __future__ import annotations

import json
import math
import statistics
import time
from pathlib import Path

from evals.infer_bench import client
from evals.speed import decode

DOMAINS = ("chat", "prose", "code", "math")


class NotExposed(Exception):
    """A server, or a run's log, has no logprobs."""


def kl_topk(base_top: list[dict], cand_top: list[dict]) -> float:
    support = {t["token"]: t["logprob"] for t in base_top}
    cand = {t["token"]: t["logprob"] for t in cand_top}
    floor = min(cand.values()) if cand else -50.0
    p = {k: math.exp(v) for k, v in support.items()}
    q = {k: math.exp(cand.get(k, floor)) for k in support}
    zp, zq = sum(p.values()), sum(q.values())
    return sum(pk / zp * math.log((pk / zp) / (q[k] / zq)) for k, pk in p.items() if pk > 0)


def argmax(top: list[dict]) -> str | None:
    return max(top, key=lambda t: t["logprob"])["token"] if top else None


def positions(base: list[dict], cand: list[dict]) -> tuple[list[tuple[float, bool]], int | None]:
    """(KL, argmax agrees) per compared position, and the first position where the greedy replies differ (None:
    they agree throughout the shorter one)."""
    out, diverged = [], None
    for i, (b, c) in enumerate(zip(base, cand)):
        bt, ct = b.get("top_logprobs") or [], c.get("top_logprobs") or []
        if bt and ct:
            out.append((kl_topk(bt, ct), argmax(bt) == argmax(ct)))
        if b.get("token") != c.get("token"):
            diverged = i
            break
    return out, diverged


def compare(pairs: list[tuple[str, list[dict], list[dict]]]) -> dict:
    """(domain, base logprobs, cand logprobs) per item -> per domain and overall: items, positions, KL mean and
    max, argmax agreement, items whose greedy replies diverged and the median position they diverged at."""
    groups: dict[str, list] = {}
    for domain, b, c in pairs:
        groups.setdefault(domain, []).append(positions(b, c))
    groups["all"] = [x for d in list(groups) for x in groups[d]]
    out = {}
    for domain, items in groups.items():
        pos = [p for ps, _ in items for p in ps]
        div = [d for _, d in items if d is not None]
        out[domain] = {"items": len(items), "positions": len(pos),
                       "kl_mean": round(statistics.fmean(k for k, _ in pos), 6) if pos else None,
                       "kl_max": round(max(k for k, _ in pos), 6) if pos else None,
                       "argmax_agree": round(sum(a for _, a in pos) / len(pos), 4) if pos else None,
                       "diverged": len(div), "diverged_at_p50": statistics.median(div) if div else None}
    return out


def ask(url: str, model: str, content: str, k: int, max_tokens: int, key: str | None) -> list[dict]:
    body = {"model": model, "messages": [{"role": "user", "content": content}], "max_tokens": max_tokens,
            "temperature": 0.0, "logprobs": True, "top_logprobs": k, "chat_template_kwargs": {"enable_thinking": False}}
    rec = client.stream(url, body, time.monotonic(), key)
    if rec["error"]:
        raise NotExposed(f"{url}: the request with logprobs failed: {rec['error'][:200]}")
    if not rec.get("logprobs"):
        raise NotExposed(f"{url}: no logprobs in the reply")
    return rec["logprobs"]


def live(base_url: str, cand_url: str, k: int, max_tokens: int, models: tuple[str, str], key: str | None = None):
    pairs = []
    for domain in DOMAINS:
        for prompt in decode.WORKLOADS[domain][0]:
            pairs.append((domain, ask(base_url, models[0], prompt, k, max_tokens, key),
                          ask(cand_url, models[1], prompt, k, max_tokens, key)))
    return pairs


def from_runs(base: Path, cand: Path):
    """The logged logprobs of the requests both runs made, paired by cell and position; the domain is the corpus."""
    pairs = []
    for cell_json in sorted((base / "cells").glob("*/cell.json")):
        other = cand / "cells" / cell_json.parent.name / "requests.jsonl"
        mine = cell_json.parent / "requests.jsonl"
        if not other.exists() or not mine.exists():
            continue
        corpus = json.loads(cell_json.read_text()).get("corpus") or cell_json.parent.name
        rows = zip(*(sorted((json.loads(x) for x in f.read_text().splitlines()), key=lambda r: r.get("index", 0))
                     for f in (mine, other)))
        for b, c in rows:
            if b.get("item") == c.get("item") and b.get("logprobs") and c.get("logprobs"):
                pairs.append((corpus, b["logprobs"], c["logprobs"]))
    if not pairs:
        raise NotExposed(f"no paired requests with logprobs in {base} and {cand} (run both with --logprobs K; an "
                         "engine without logprobs logs none)")
    return pairs


def table(result: dict) -> str:
    rows = [f"{'domain':<8} {'items':>5} {'positions':>9} {'KL mean':>9} {'KL max':>8} {'argmax':>7} {'diverged':>8}"]
    for d, r in result.items():
        kl = "-" if r["kl_mean"] is None else f"{r['kl_mean']:.4f}"
        mx = "-" if r["kl_max"] is None else f"{r['kl_max']:.3f}"
        ag = "-" if r["argmax_agree"] is None else f"{100 * r['argmax_agree']:.1f}%"
        rows.append(f"{d:<8} {r['items']:>5} {r['positions']:>9} {kl:>9} {mx:>8} {ag:>7} {r['diverged']:>8}")
    return "\n".join(rows)
