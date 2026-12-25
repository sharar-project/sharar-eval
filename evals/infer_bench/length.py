"""Output length of two runs of one spec, paired by request: a lossy option that makes the model write more, above all
while it reasons, gives back part of its tok/s gain, since a user waits for the answer and not for a token rate.

Per cell: the ratio of the tokens each run spent on the same items (completion tokens, thinking included) with a 95%
interval, the thinking's share of them, and how many replies hit the output cap. The interval is the normal one of the
log ratio of two paired means. A capped reply hides how long it would have run, so where the candidate caps more the
ratio is a lower bound. Thinking tokens are the reply's tokens split by characters: the chat API does not count them.
"""
from __future__ import annotations

import math

from evals.infer_bench import metrics


def thinking_tokens(rec: dict) -> float:
    think, text = len(rec.get("reasoning") or ""), len(rec.get("text") or "")
    return metrics.tokens(rec) * think / (think + text) if think else 0.0


def paired(base: list[dict], cand: list[dict]) -> dict | None:
    """The comparison over the requests both runs answered; an item sent twice counts at its first index only."""
    by_index, pairs, seen = {r["index"]: r for r in cand}, [], set()
    for b in sorted(base, key=lambda r: r["index"]):
        c = by_index.get(b["index"])
        if not c or c["item"] != b["item"] or b["item"] in seen or b.get("error") or c.get("error"):
            continue
        seen.add(b["item"])
        if metrics.tokens(b) and metrics.tokens(c):
            pairs.append((b, c))
    if not pairs:
        return None
    n = len(pairs)
    tb, tc = ([metrics.tokens(p[k]) for p in pairs] for k in (0, 1))
    return {"n": n, "base": sum(tb) / n, "cand": sum(tc) / n, **ratio(tb, tc),
            "thinking": [sum(thinking_tokens(p[k]) for p in pairs) / n for k in (0, 1)],
            "capped": [sum(p[k].get("finish") == "length" for p in pairs) for k in (0, 1)]}


def ratio(base: list[float], cand: list[float]) -> dict:
    """cand's total over base's, paired, with its 95% interval and the variance of its logarithm."""
    n = len(base)
    mb, mc = sum(base) / n, sum(cand) / n
    var = sum((c / mc - b / mb) ** 2 for b, c in zip(base, cand)) / n / max(1, n - 1)
    return {**interval(math.log(mc / mb), var), "log_var": var}


def typical(base: list[float], cand: list[float]) -> dict:
    """The geometric mean of cand / base over the items, as `ratio` gives it: every question weighs the same, however long
    its answer. A total is decided by its few longest answers, whose length changes from run to run."""
    n, logs = len(base), [math.log(c / b) for b, c in zip(base, cand)]
    m = sum(logs) / n
    var = sum((x - m) ** 2 for x in logs) / n / max(1, n - 1)
    return {**interval(m, var), "log_var": var}


def interval(log_ratio: float, var: float) -> dict:
    half = 1.96 * math.sqrt(var)
    return {"ratio": math.exp(log_ratio), "ci95": [math.exp(log_ratio - half), math.exp(log_ratio + half)]}


def pooled(cells: list[dict]) -> dict | None:
    """The geometric mean of the cells' ratios, each cell weighing the same, as the gate's speed gain takes them."""
    if not cells:
        return None
    k = len(cells)
    return {"cells": k, **interval(sum(math.log(c["ratio"]) for c in cells) / k, sum(c["log_var"] for c in cells) / k ** 2)}


def longer(length: dict | None) -> bool:
    return bool(length) and length["ci95"][0] > 1.0


def text(length: dict) -> str:
    return f"x{length['ratio']:.3f} [{length['ci95'][0]:.3f}, {length['ci95'][1]:.3f}]"
