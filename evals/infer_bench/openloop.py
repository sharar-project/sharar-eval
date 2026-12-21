"""`poisson:RATE[/MAX]` dispatch: open-loop arrivals, for tail latency under load.

Arrival times are drawn from a seeded exponential (mean 1/RATE seconds apart), seeded by the spec's seed and the
cell's name, so two runs of a spec send the same schedule. Each request is sent at its arrival time on its own thread,
whatever the engine is doing (open loop), but at most MAX are in flight: an arrival that finds MAX in flight waits for
a slot and is counted late. A cell sends the spec's count for its corpus, else max(min_requests, RATE x 60), a minute
of arrivals.

Latency counts from the scheduled arrival, so a wait for a slot is in it as a user would see it: TTFT to the first
content chunk, end to end to the stream's close. Throughput is over the arrival window (first send to last send):
output tokens streamed inside it, placed on chunks as in the steady-state window (metrics.py), over its length, and the
arrival rate achieved, which falls below RATE when the cap holds arrivals back.
"""
from __future__ import annotations

import math
import random
import statistics
import threading
import time

from evals.infer_bench import client, metrics

SECONDS = 60  # default cell length in arrivals
LATE_S = 0.05  # sent this long after its arrival: held back by the cap, not by thread start-up


def schedule(rate: float, n: int, seed: str) -> list[float]:
    """n arrival times in seconds from the cell's start, the first at 0."""
    rng = random.Random(seed)
    out, t = [], 0.0
    for _ in range(n):
        out.append(round(t, 6))
        t += rng.expovariate(rate)
    return out


def requests(spec, corpus: str, rate: float) -> int | None:
    count = spec.requests.get(corpus) or spec.requests.get("*") or max(spec.min_requests, math.ceil(SECONDS * rate))
    return None if count == "all" else count


def send(url: str, key: str | None, bodies: list[dict], arrivals: list[float], cap: int) -> list[dict]:
    """Every body at its arrival time, at most `cap` in flight; each record carries its scheduled arrival."""
    t0, slots, recs, threads = time.monotonic(), threading.Semaphore(cap), [None] * len(bodies), []

    def one(k: int) -> None:
        try:
            recs[k] = {"index": k, "scheduled": arrivals[k], **client.stream(url, bodies[k], t0, key)}
        finally:
            slots.release()

    for k, at in enumerate(arrivals):
        time.sleep(max(0.0, t0 + at - time.monotonic()))
        slots.acquire()
        threads.append(threading.Thread(target=one, args=(k,), daemon=True))
        threads[-1].start()
    for t in threads:
        t.join()
    return recs


def peak(recs: list[dict]) -> int:
    """Most requests in flight at once, from the log's send and close times."""
    events = sorted([(r["sent"], 1) for r in recs] + [(r["done"], -1) for r in recs], key=lambda e: (e[0], e[1]))
    level = top = 0
    for _, step in events:
        level += step
        top = max(top, level)
    return top


def summarize(recs: list[dict], rate: float, cap: int, more: dict[int, list[str]] | None = None) -> dict:
    flagged, reasons = metrics.guard(recs, more)
    good = [r for r in recs if not r.get("error") and r.get("chunks")]
    sent = sorted(r["sent"] for r in recs)
    w0, w1 = (sent[0], sent[-1]) if len(sent) > 1 and sent[-1] > sent[0] else (None, None)
    in_window = sum(k for r in good for t, k in metrics.chunk_tokens(r) if w0 is not None and w0 <= t <= w1)
    ttft = [r["chunks"][0][0] - r["scheduled"] for r in good]
    e2e = [r["done"] - r["scheduled"] for r in good]
    rates = [(metrics.tokens(r) - 1) / (r["chunks"][-1][0] - r["chunks"][0][0]) for r in good
             if metrics.tokens(r) > 1 and r["chunks"][-1][0] > r["chunks"][0][0]]
    late = sum(1 for r in recs if r["sent"] - r["scheduled"] > LATE_S)
    prompt = sum((r.get("usage") or {}).get("prompt_tokens") or 0 for r in good)
    cached = sum(((r.get("usage") or {}).get("prompt_tokens_details") or {}).get("cached_tokens") or 0 for r in good)
    if w0 is None:
        reasons.append("no arrival window (fewer than two requests)")
    r2 = lambda v, d=4: None if v is None else round(v, d)  # noqa: E731
    return {
        "concurrency": peak(recs), "rate": rate, "max_in_flight": cap, "requests": len(recs),
        "window_s": r2(w1 - w0 if w0 is not None else None),
        "steady_tps": r2(in_window / (w1 - w0), 2) if w0 is not None else None,
        "achieved_rate": r2((len(sent) - 1) / (w1 - w0), 3) if w0 is not None else None, "late": late,
        "per_request_tps_p50": r2(statistics.median(rates), 2) if rates else None,
        "per_request_tps_p10": r2(metrics.percentile(rates, 10), 2) if rates else None,
        "ttft_p50_s": r2(statistics.median(ttft)) if ttft else None, "ttft_p99_s": r2(metrics.percentile(ttft, 99)),
        "e2e_p50_s": r2(statistics.median(e2e)) if e2e else None, "e2e_p99_s": r2(metrics.percentile(e2e, 99)),
        "output_tokens": sum(metrics.tokens(r) for r in good),
        "prompt_tokens": prompt, "cached_share": round(cached / prompt, 4) if prompt else None,
        "finish": {f: sum(1 for r in good if str(r.get("finish")) == f) for f in sorted({str(r.get("finish")) for r in good})},
        "flagged": metrics.flag_counts(flagged), "invalid": reasons or None,
    }
