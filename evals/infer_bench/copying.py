"""How much of a reply an n-gram lookup would have named from the conversation before it: the text a drafter gets by copying.

The lookup is prompt-lookup decoding as engines ship it: the longest of the last KEYS tokens seen before, its latest place,
and what followed there. A token is copied when that names it. The share describes a session and decides nothing: its kind
is the work that was asked for (gather.KINDS).
"""
from __future__ import annotations

import json

KEYS = (8, 5, 3)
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
