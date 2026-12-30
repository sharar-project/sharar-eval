"""Whether a drafter gains by copying: accepted length on the tokens an n-gram lookup would have named, and on the rest.

A drafter gains most where a reply repeats text already in the conversation, which a lookup without a model gets for
nothing. The lookup is prompt-lookup decoding as engines ship it: the longest of the last KEYS tokens seen before, its
latest place, and what followed there. A token is copied when that names it, new when not.

split() tells the two apart token by token, from the draft rounds an engine reports (Hibana's request traces, `run
--engine-traces DIR`, or vLLM's stream with token ids, `--token-ids`: a chunk is a round); no rounds, no split. A round is shared equally by the tokens it emitted, and the accepted length
of a kind of token is its count over its shares. Beside it stands what the lookup alone would accept (DEPTH tokens a
draft) on the same replies. Adding perfect copying to a learned drafter moved its number on new tokens by 0.1% in
simulation (Flash-Next, Muse). Thinking and the rest are kept apart: both hold copied text, in different shares.

New is not the same as hard: a learned drafter names from half (sampled thinking) to nine tenths (grade-school math) of
the new tokens.

label() gives a turn's copied share. It makes no level: turns are mixtures, those under 30% hold a third of all copied tokens.
A level is a kind of session, set by the work asked for (gather.KINDS).
"""
from __future__ import annotations

import json
import urllib.request
from pathlib import Path

KEYS = (8, 5, 3)
DEPTH = 7
THINK_END = "\n</think>\n\n"


def tokenizer():
    from tokenizers import Tokenizer

    from evals import datasets, long_context
    datasets.ensure(["long_context/tokenizer.json"])
    return Tokenizer.from_file(str(long_context.DEFAULT_TOKENIZER))


class Lookup:
    """The text of one conversation so far and where each n-gram last ended."""

    def __init__(self):
        self.ids: list[int] = []
        self.seen = {n: {} for n in KEYS}

    def add(self, tokens: list[int], keep: bool = True) -> list[bool]:
        """Append tokens; for each, whether the lookup named it from what stood before it. `keep` false takes them back."""
        ids, hits, undo, before = self.ids, [], [], len(self.ids)
        for t in tokens:
            hit = False
            for n in KEYS:
                if len(ids) >= n and (at := self.seen[n].get(tuple(ids[-n:]))) is not None:
                    hit = ids[at] == t
                    break
            hits.append(hit)
            for n in KEYS:  # an n-gram becomes known once something followed it
                if len(ids) >= n:
                    key = tuple(ids[-n:])
                    if not keep:
                        undo.append((n, key, self.seen[n].get(key)))
                    self.seen[n][key] = len(ids)
            ids.append(t)
        for n, key, at in reversed(undo):
            if at is None:
                del self.seen[n][key]
            else:
                self.seen[n][key] = at
        if not keep:
            del ids[before:]
        return hits


def replies(task: dict, tok, texts):
    """For each row of a session that `texts(row)` gives a reply for (None: skip it): (row, the lookup's hits in it)."""
    ids = lambda text: tok.encode(text, add_special_tokens=False).ids  # noqa: E731
    lookup, read = Lookup(), 0
    lookup.add(ids(json.dumps(task["tools"])))
    for row in task["rows"]:
        for m in task["messages"][read:row["upto"]]:
            lookup.add(ids(reply_text(m) if m["role"] == "assistant" else m.get("content") or ""))
        read = max(read, row["upto"])
        if (text := texts(row)) is not None:
            yield row, lookup.add(ids(text), keep=False)


def label(task: dict, tok, texts) -> None:
    """Of each row's recorded reply: the copied share, the share that is thinking, and the copied share outside it: of all text before it, and
    without the thinking of its own turn. Models draft an answer in their thinking and write it out again, which makes new text a copy too."""
    share = lambda hits: round(sum(hits) / max(1, len(hits)), 4)  # noqa: E731
    for row, hits in replies(task, tok, texts):
        n = thinking(texts(row), tok)
        row.update(copied=share(hits), thinking=round(n / max(1, len(hits)), 4), copied_reply=share(hits[n:]))
    for row, hits in replies(task, tok, lambda row: None if (text := texts(row)) is None else text.partition(THINK_END)[2]):
        row["copied_earlier"] = share(hits)


def thinking(text: str, tok) -> int:
    """Tokens of a reply_text up to the end of its thinking."""
    head, end, _ = text.partition(THINK_END)
    return len(tok.encode(head + end, add_special_tokens=False).ids) if head and end else 0


def reply_text(m: dict) -> str:
    """An assistant message about as the chat template writes it."""
    calls = ""
    for c in m.get("tool_calls") or []:
        args = c["function"]["arguments"]
        try:
            args = json.loads(args or "{}") if isinstance(args, str) else args
        except ValueError:  # a live reply cut inside its call
            args = {"": args}
        calls += f"<tool_call>\n<function={c['function']['name']}>\n" + "".join(
            f"<parameter={k}>\n{v if isinstance(v, str) else json.dumps(v)}\n</parameter>\n" for k, v in args.items()) + "</function>\n</tool_call>"
    return f"{m.get('reasoning_content') or ''}{THINK_END}{m.get('content') or ''}{calls}"


def traced(directory: Path, start: float, end: float) -> list[dict]:
    """The speculative requests Hibana traced between two wall-clock times: prompt and output ids, tokens a round."""
    out = []
    for path in sorted(directory.glob("traces-*.jsonl")):
        if path.stat().st_mtime < start:
            continue
        with open(path, encoding="utf-8") as f:
            for line in f:
                r = json.loads(line)
                if r.get("spec") and r["arrival"] >= start and r["finish"] <= end:
                    out.append({"prompt": r["prompt_ids"], "output": r["output_ids"], "rounds": [x["a"] + 1 for x in r["spec"]["rounds"]]})
    return out


def streamed(recs: list[dict]) -> list[dict]:
    """The same from replies streamed with their token ids (client.py), which leave the records: a chunk is a round, the
    first one the prefill's. A reply whose ids are not all there is left out."""
    out = []
    for r in recs:
        prompt, ids = r.pop("prompt_ids", None), r.pop("output_ids", None)
        if prompt and ids and r.get("scored", True) and not r["error"] and len(ids) == (r["usage"] or {}).get("completion_tokens"):
            out.append({"prompt": prompt.tolist(), "output": ids.tolist(), "rounds": r["rounds"][1:], "thought": r.get("thought_tokens", 0)})
    return out


def merged(recs: list[dict], spec: dict | None) -> str | None:
    """Why the chunks are not the rounds: a server that lags joins several into one, which then looks like more accepted
    tokens than its own counter has."""
    seen = sum(size - 1 for r in recs for size in r.get("rounds", ())[1:])
    counted = (spec or {}).get("accepted")
    return f"the chunks hold {seen} accepted tokens and the server counted {counted}" if counted is not None and seen > 1.05 * counted + 10 else None


def think_end(url: str) -> int | None:
    """The served model's `</think>`, where that is one token."""
    try:
        req = urllib.request.Request(url + "/tokenize", b'{"prompt": "</think>", "add_special_tokens": false}', {"Content-Type": "application/json"})
        with urllib.request.urlopen(req, timeout=60) as r:
            ids = json.loads(r.read())["tokens"]
    except (OSError, ValueError, KeyError):
        return None
    return ids[0] if len(ids) == 1 else None


def split(requests: list[dict], think_end: int | None) -> dict | None:
    """{"thinking"|"rest": {"copied"|"new": {tokens, accept_length, ngram_accept_length}}} over the requests' tokens.
    `think_end`: the token that closes the thinking, None for a run without."""
    sums: dict[tuple, list] = {}
    for r in requests:
        lookup = Lookup()
        lookup.add(r["prompt"])
        out = r["output"]
        hits = lookup.add(out)
        thought = r["thought"] if "thought" in r else out.index(think_end) + 1 if think_end in out else len(out) if think_end is not None else 0
        first = max(0, len(out) - sum(r["rounds"]))  # the prefill's own token, before the first round
        own, alone = shares(r["rounds"], len(out) - first), shares(lookup_rounds(hits[first:]), len(out) - first)
        for i, (a, b) in enumerate(zip(own, alone), first):
            t = sums.setdefault(("thinking" if i < thought else "rest", "copied" if hits[i] else "new"), [0, 0.0, 0.0])
            t[0], t[1], t[2] = t[0] + 1, t[1] + a, t[2] + b
    if not sums:
        return None
    return {part: {kind: {"tokens": t[0], "accept_length": round(t[0] / t[1], 3), "ngram_accept_length": round(t[0] / t[2], 3)}
                   for kind in ("new", "copied") if (t := sums.get((part, kind)))} for part in ("thinking", "rest")}


def shares(sizes: list[int], n: int) -> list[float]:
    """For each of n tokens, its share of the round that emitted it; a last round cut by the end counts whole."""
    out: list[float] = []
    for size in sizes:
        size = min(size, n - len(out))
        out += [1 / size] * size
    return out


def lookup_rounds(hits: list[bool]) -> list[int]:
    """Tokens a round of the lookup drafter: the run it gets right, at most DEPTH, and the target's own token."""
    out, i = [], 0
    while i < len(hits):
        run = 0
        while run < DEPTH and i + run < len(hits) and hits[i + run]:
            run += 1
        out.append(min(run + 1, len(hits) - i))
        i += run + 1
    return out

