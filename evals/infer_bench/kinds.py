"""Do the kinds of session (gather.KINDS) work as levels of copying? Decided by limits written down before any trial.

    sharar-eval infer-bench gather --url URL --kind new|mixed|copied --out SET_KIND ...      # one set a kind, the same repositories
    sharar-eval infer-bench run --url URL --engine E --corpus traces:SET_NEW,traces:SET_MIXED,traces:SET_COPIED \\
        --dispatch agents:4/4q --token-ids --out RUN                     # once with an n-gram drafter, once with a learned one
    sharar-eval infer-bench kinds --ngram RUN --learned RUN

As in SPEED-Bench, the work asked for sets a session's kind; what it copied only checks that. The kinds work when all four hold:

1. apart: by copied share, every `new` session is below every `mixed` one, and every `mixed` one below every `copied` one;
2. lookup: an n-gram drafter's accepted length rises from kind to kind and is at least LOOKUP times as long on `copied` as on `new`;
3. learned: a learned drafter's lead over it is at least LEAD times as large on `new` as on `copied`;
4. replay: over each kind's scored turns, the live replies copy within DRIFT of what the recorded ones did.

Judged on whole replies first. Where only the text outside thinking passes, the kinds are levels of that text, and a speed
over whole replies must not be reported by kind.
"""
from __future__ import annotations

import json
from pathlib import Path

from evals.infer_bench import copying, scorecard

LOOKUP, LEAD, DRIFT = 1.5, 1.2, 0.1  # one turn copies some 0.10 (sd) more or less than its recording, and a trial has 16 a kind
ORDER = ("new", "mixed", "copied")


def pooled(split: dict, parts: tuple[str, ...]) -> float | None:
    """Accepted length over the parts of a cell's `copying`."""
    cells = [x for p in parts for x in split.get(p, {}).values()]
    rounds = sum(x["tokens"] / x["accept_length"] for x in cells)
    return sum(x["tokens"] for x in cells) / rounds if rounds else None


def replayed(corpus: str, log: Path) -> dict[str, list[int]]:
    """Copied and all tokens of the scored turns' live replies and of the recorded ones, in one tokenizer: whole, and outside thinking."""
    from evals.infer_bench import agents
    tok, live = copying.tokenizer(), {}
    for line in log.read_text().splitlines():
        r = json.loads(line)
        if r["scored"] and not r["error"]:
            live[r["item"]] = copying.reply_text({"reasoning_content": r["reasoning"], "content": r["text"],
                                                  "tool_calls": [{"function": c} for c in r.get("tool_calls") or []]})
    out = {"whole": [0, 0, 0, 0], "reply": [0, 0, 0, 0]}
    for task in agents.load(corpus):
        for row, hits in copying.replies(task, tok, lambda row: live.get(row["turn_id"])):
            n = copying.thinking(live[row["turn_id"]], tok)
            size = row["target_output_tokens"]
            for key, got, share, weight in (("whole", hits, row["copied"], size), ("reply", hits[n:], row["copied_reply"], size * (1 - row["thinking"]))):
                a = out[key]
                a[0], a[1], a[2], a[3] = a[0] + sum(got), a[1] + len(got), a[2] + share * weight, a[3] + weight
    return out


def judge(sessions: dict[str, list[float]], ngram: dict, learned: dict, drift: dict) -> dict:
    """{limit: (held, what was seen)}; `sessions` copied share by kind, the others one number a kind."""
    low, mid, high = (sessions[k] for k in ORDER)
    fmt = lambda d: ", ".join(f"{k} {d[k]:.2f}" for k in ORDER)  # noqa: E731
    lead = {k: learned[k] / ngram[k] for k in ORDER}
    return {"apart": (max(low) < min(mid) and max(mid) < min(high), ", ".join(f"{k} {min(sessions[k]):.0%} to {max(sessions[k]):.0%}" for k in ORDER)),
            "lookup": (ngram["new"] < ngram["mixed"] < ngram["copied"] and ngram["copied"] >= LOOKUP * ngram["new"], fmt(ngram)),
            "learned": (lead["new"] >= LEAD * lead["copied"], f"lead {fmt(lead)}"),
            "replay": (all(abs(d) <= DRIFT for d in drift.values()), f"live minus recorded {', '.join(f'{k} {drift[k]:+.0%}' for k in ORDER)}")}


def cmd(args) -> int:
    seen: dict[str, dict] = {}
    for drafter in ("ngram", "learned"):
        run = Path(getattr(args, drafter))
        for name, cell in scorecard.load(run)[1].items():
            manifest = json.loads((Path(cell["corpus"].split(":", 1)[1]).expanduser() / "manifest.json").read_text())
            if cell["invalid"] or not cell.get("copying"):
                raise SystemExit(f"infer-bench: {run} {name}: {cell['invalid'] or cell.get('copying_missing') or 'no draft rounds (--token-ids, --engine-traces)'}")
            if any("copied_reply" not in s for s in manifest["sessions"]):
                raise SystemExit(f"infer-bench: {cell['corpus']} was written before there were kinds: gather --write writes it again")
            k = seen.setdefault(manifest.get("kind", "mixed"), {"sessions": manifest["sessions"]})
            k[drafter] = cell["copying"]
            k.setdefault("replay", replayed(cell["corpus"], run / "cells" / name / "requests.jsonl"))
    if missing := [f"{k} ({d})" for k in ORDER for d in ("ngram", "learned") if d not in seen.get(k, {})]:
        raise SystemExit(f"infer-bench: no cell for {', '.join(missing)}")
    held = {}
    for title, share, parts in (("whole", "copied", ("thinking", "rest")), ("reply", "copied_reply", ("rest",))):
        al = {d: {k: pooled(seen[k][d], parts) for k in ORDER} for d in ("ngram", "learned")}
        drift = {k: (a[0] / max(1, a[1]) - a[2] / max(1, a[3])) for k in ORDER for a in [seen[k]["replay"][title]]}
        verdict = judge({k: [s[share] for s in seen[k]["sessions"]] for k in ORDER}, al["ngram"], al["learned"], drift)
        held[title] = all(ok for ok, _ in verdict.values())
        print("whole replies" if title == "whole" else "outside thinking")
        for limit, (ok, what) in verdict.items():
            print(f"  {'holds' if ok else 'FAILS':<6} {limit:<8} {what}")
    print("the kinds work as levels" if held["whole"] else "the kinds work as levels of the text outside thinking only" if held["reply"] else "the kinds do not work as levels")
    return 0 if any(held.values()) else 1


def add_parser(sub) -> None:
    p = sub.add_parser("kinds", help="whether new, mixed and copied sessions work as levels, from one run with an n-gram drafter and one with a learned one")
    p.add_argument("--ngram", required=True, help="a run over the three sets with an n-gram drafter")
    p.add_argument("--learned", required=True, help="the same with a learned drafter")
    p.set_defaults(fn=cmd)
