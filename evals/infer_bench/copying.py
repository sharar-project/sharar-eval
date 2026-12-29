"""How much of a reply copies its context: the share of its tokens an n-gram lookup would have drafted right.

A drafter gains most where a reply repeats text already in the conversation, which a lookup without a model gets for
nothing. So every recorded turn has a level, and speed and accepted length are reported per level: a gain on `high`
alone is copying.

The lookup is prompt-lookup decoding as engines ship it: the longest of the last KEYS tokens seen before, its latest
place, and what followed there. A token counts as copied when that names it. `rounds` is what such a
drafter would need with DEPTH tokens a draft: the baseline a learned drafter has to beat. Both need only the text and
the pinned tokenizer, so they are the same for every engine and need nothing from it.
"""
from __future__ import annotations

import json

KEYS = (8, 5, 3)
DEPTH = 7
LEVELS = (("low", 0.0), ("mixed", 0.3), ("high", 0.5))  # a level's lowest share: half, a quarter and a sixth of `claude-code`'s tokens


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
    """Each row's level, from its recorded reply."""
    for row, hits in replies(task, tok, texts):
        copied = sum(hits) / max(1, len(hits))
        row.update(copied=round(copied, 4), level=level(copied))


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
    return f"{m.get('reasoning_content') or ''}\n</think>\n\n{m.get('content') or ''}{calls}"


def rounds(hits: list[bool]) -> int:
    """Rounds the lookup drafter would take: each gives the run it gets right, at most DEPTH, and the target's own token."""
    n = i = 0
    while i < len(hits):
        run = 0
        while run < DEPTH and i + run < len(hits) and hits[i + run]:
            run += 1
        i, n = i + run + 1, n + 1
    return n


def level(copied: float) -> str:
    return [name for name, low in LEVELS if copied >= low][-1]
