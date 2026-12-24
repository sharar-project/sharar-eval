"""What a cell's log says: the steady-state window, per-request rates, the degeneration guard.

Steady-state window, for N requests in flight as a closed loop (each stream sends its next request as its last ends):
from the moment every stream's first request has streamed its first token (ramp-up over) to the moment the first
stream finds the queue empty (drain begins). Inside it every slot holds a request, so with continuous batching the
engine is as full as N allows; natural stops refill at once, and the prefills of refills are inside the window, so the
rate is "mixed steady-state" (decode with the prefills real traffic brings). A request's tokens are placed on its
chunks in proportion to their text (an engine that speculates streams several tokens per chunk), and only tokens
inside the window count.
"""
from __future__ import annotations

import statistics
import zlib

# zlib's compressed/raw size: prose is ~0.35, code ~0.25; a decoding loop repeating a phrase falls under 0.1.
REPETITIVE_RATIO = 0.10
REPETITIVE_MIN_CHARS = 400
INVALID_SHARE = 0.10  # a cell with more flagged replies than this is not reported


def tokens(rec: dict) -> int:
    usage = rec.get("usage") or {}
    return usage.get("completion_tokens") or len(rec.get("chunks") or [])


def chunk_tokens(rec: dict) -> list[tuple[float, float]]:
    """(time, tokens) per chunk: the request's tokens spread over its chunks in proportion to their characters."""
    chunks, n = rec.get("chunks") or [], tokens(rec)
    if not chunks:
        return []
    chars = sum(c for _, c in chunks)
    return [(t, n * c / chars if chars else n / len(chunks)) for t, c in chunks]


def window(recs: list[dict]) -> tuple[float, float] | None:
    by_stream: dict[int, list[dict]] = {}
    for r in recs:
        by_stream.setdefault(r["stream"], []).append(r)
    starts, ends = [], []
    for rs in by_stream.values():
        rs.sort(key=lambda r: r["sent"])
        first = rs[0]
        starts.append(first["chunks"][0][0] if first.get("chunks") else first["done"])
        ends.append(rs[-1]["done"])
    w0, w1 = max(starts), min(ends)
    return (w0, w1) if w1 > w0 else None


def percentile(values: list[float], q: float) -> float | None:
    """Nearest rank."""
    if not values:
        return None
    s = sorted(values)
    return s[min(len(s) - 1, max(0, int(round(q / 100 * len(s) + 0.5)) - 1))]


def flags(rec: dict) -> list[str]:
    """Why a reply cannot be trusted for speed: speculation drafts repetitive text easily, so broken output is fast."""
    if rec.get("error"):
        return ["error"]
    out = []
    if not rec.get("chunks") or tokens(rec) == 0:
        out.append("empty")
    text = (rec.get("reasoning") or "") + (rec.get("text") or "")
    limit = rec.get("repetitive_ratio") or REPETITIVE_RATIO  # an item whose correct answer is repetitive carries its own
    if len(text) >= REPETITIVE_MIN_CHARS and len(zlib.compress(text.encode())) / len(text.encode()) < limit:
        out.append("repetitive")
    return out


def guard(recs: list[dict], more: dict[int, list[str]] | None = None) -> tuple[dict[int, list[str]], list[str]]:
    """The degeneration guard over a cell: each request's flags (with `more`, flags from elsewhere by position, the
    reference checks) and the reasons it makes the cell invalid."""
    flagged = {i: f for i, r in enumerate(recs) if (f := flags(r) + (more or {}).get(i, []))}
    failed = sum(1 for f in flagged.values() if "error" in f)
    # A 429 is the engine's admission limit, not a fault: the cell asks for more in flight than the server queues.
    refused = sum(1 for r in recs if "429" in str(r.get("error") or ""))
    reasons = [f"{failed - refused} requests failed"] if failed - refused else []
    if refused:
        reasons.append(f"{refused} requests refused (HTTP 429): the engine queues fewer than this cell keeps in flight")
    if len(flagged) > INVALID_SHARE * len(recs):
        reasons.append(f"{len(flagged)} of {len(recs)} replies flagged")
    return flagged, reasons


def flag_counts(flagged: dict[int, list[str]]) -> dict[str, int]:
    return {f: sum(1 for v in flagged.values() if f in v) for f in sorted({x for v in flagged.values() for x in v})}


def summarize(recs: list[dict], n: int, more: dict[int, list[str]] | None = None) -> dict:
    flagged, reasons = guard(recs, more)
    good = [r for r in recs if not r.get("error") and r.get("chunks")]
    w = window(recs)
    in_window = sum(k for r in good for t, k in chunk_tokens(r) if w and w[0] <= t <= w[1])
    rates = [(tokens(r) - 1) / (r["chunks"][-1][0] - r["chunks"][0][0]) for r in good
             if tokens(r) > 1 and r["chunks"][-1][0] > r["chunks"][0][0]]
    ttft = [r["chunks"][0][0] - r["sent"] for r in good]
    prompt = sum((r.get("usage") or {}).get("prompt_tokens") or 0 for r in good)
    cached = sum(((r.get("usage") or {}).get("prompt_tokens_details") or {}).get("cached_tokens") or 0 for r in good)
    waited = sum(ttft)
    decoding = [(tokens(r) - 1, r["chunks"][-1][0] - r["chunks"][0][0]) for r in good if tokens(r) > 1]
    if not w:
        reasons.append("no steady-state window (too few requests for the streams)")
    return {
        "concurrency": n, "requests": len(recs),
        "window_s": round(w[1] - w[0], 4) if w else None,
        "steady_tps": round(in_window / (w[1] - w[0]), 2) if w else None,
        "per_request_tps_p50": round(statistics.median(rates), 2) if rates else None,
        "per_request_tps_p10": round(percentile(rates, 10), 2) if rates else None,
        "ttft_p50_s": round(statistics.median(ttft), 4) if ttft else None,
        "ttft_p99_s": round(percentile(ttft, 99), 4) if ttft else None,
        # Prefill and decode apart, over the whole cell: at closed:1 neither depends on how long the answers ran (at more
        # in flight the wait for a first token also holds the queue). A request's first chunk belongs to the prefill.
        "prefill_tps": round((prompt - cached) / waited, 2) if waited else None,
        "decode_tps": round(sum(n for n, _ in decoding) / t, 2) if (t := sum(d for _, d in decoding)) else None,
        "output_tokens": sum(tokens(r) for r in good),
        "prompt_tokens": prompt, "cached_share": round(cached / prompt, 4) if prompt else None,
        "finish": {f: sum(1 for r in good if str(r.get("finish")) == f) for f in sorted({str(r.get("finish")) for r in good})},
        "flagged": flag_counts(flagged),
        "invalid": reasons or None,
    }
