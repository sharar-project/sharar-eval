"""The hidden split: a keyed share of every corpus that public runs never send, so an engine tuned on public numbers
cannot have been tuned on the items that decide its RSI objective.

An item is hidden when HMAC-SHA256(key, its split id), read as a fraction of 2^64, falls under SHARE; a pool with no
item under it hides its lowest one, and a pool all under it keeps its highest public, so every split of a non-empty
corpus holds an item. The split id is the item id, or the row's `split_id` when items share a source (toolcall's turns:
their agent task, so a task is hidden in the agent and the toolcall corpus alike). The key is HIBANA_INFER_BENCH_HIDDEN_KEY, or the contents of the file HIBANA_INFER_BENCH_HIDDEN_KEY_FILE
(SHARAR_ also works, evals/env.py). Rotation is a new key per release: run.json records the key's fingerprint, never
the key, and the fingerprint is part of the spec hash, since another key sends other items.

Whoever holds the key runs both splits; an agent improving the engine never gets it. Its public runs leave the hidden
share out through the membership file instead: `infer-bench hidden-ids --out FILE`, run with the key, writes every
pool's hidden split ids and the key's fingerprint, and HIBANA_INFER_BENCH_HIDDEN_IDS=FILE makes a run without the key
send the same public items (and record the same fingerprint) as one with it; a pool the file does not list is refused.
With neither there is no hidden split: `public` then sends every item, hidden share included, and says so; such a run
records no fingerprint, so it is no stand-in for an agent's public runs. `hidden` always needs the key.
"""
from __future__ import annotations

import hashlib
import hmac
import json
from pathlib import Path

from evals.env import setting

SHARE = 0.20
SPLITS = ("public", "hidden")


def key() -> bytes | None:
    if value := setting("INFER_BENCH_HIDDEN_KEY"):
        return value.encode()
    if path := setting("INFER_BENCH_HIDDEN_KEY_FILE"):
        p = Path(path).expanduser()
        if not p.is_file():
            raise SystemExit(f"infer-bench: the hidden key file {p} does not exist")
        return p.read_bytes().strip() or None
    return None


def fingerprint(k: bytes | None) -> str | None:
    """Names a key in run.json without revealing it (a separate hash, not the HMAC the split uses)."""
    return "sha256:" + hashlib.sha256(b"infer-bench hidden key\0" + k).hexdigest()[:12] if k else None


def membership() -> dict | None:
    """The membership file HIBANA_INFER_BENCH_HIDDEN_IDS names: {"split_key": fingerprint, "pools": {pool: [ids]}}."""
    if not (path := setting("INFER_BENCH_HIDDEN_IDS")):
        return None
    p = Path(path).expanduser()
    if not p.is_file():
        raise SystemExit(f"infer-bench: the hidden-ids file {p} does not exist")
    return json.loads(p.read_text())


def split_key(k: bytes | None) -> str | None:
    """The fingerprint a spec records: the key's, else the membership file's; both set, they must agree."""
    ids = membership()
    if k and ids and ids["split_key"] != fingerprint(k):
        raise SystemExit("infer-bench: the hidden-ids file was made with another key than the one set")
    return fingerprint(k) if k else ids and ids["split_key"]


def split_id(row: dict) -> str:
    return row.get("split_id") or row["id"]


def position(k: bytes, item_id: str) -> float:
    return int.from_bytes(hmac.new(k, item_id.encode(), hashlib.sha256).digest()[:8], "big") / 2 ** 64


def hidden_ids(rows: list[dict], k: bytes) -> set[str]:
    pos = {split_id(r): position(k, split_id(r)) for r in rows}
    hidden = {i for i, p in pos.items() if p < SHARE}
    if pos and not hidden:
        hidden = {min(pos, key=pos.get)}
    if pos and len(hidden) == len(pos) > 1:
        hidden.discard(max(pos, key=pos.get))
    return hidden


def select(rows: list[dict], split: str, k: bytes | None, pool: str | None = None) -> list[dict]:
    """The rows of a corpus's pool on one side of the split, in pool order. `pool` names it in the membership file."""
    if split not in SPLITS:
        raise SystemExit(f"infer-bench: split {split!r} is not {' or '.join(SPLITS)}")
    if k is None:
        if split == "hidden":
            raise SystemExit("infer-bench: the hidden split needs its key: set HIBANA_INFER_BENCH_HIDDEN_KEY or "
                             "HIBANA_INFER_BENCH_HIDDEN_KEY_FILE")
        if not rows or (ids := membership()) is None:
            return rows
        if pool not in ids["pools"]:
            raise SystemExit(f"infer-bench: the hidden-ids file does not list pool {pool!r}; whoever holds the key "
                             "runs `infer-bench hidden-ids` over it")
        hidden = set(ids["pools"][pool])
    else:
        hidden = hidden_ids(rows, k)
    return [r for r in rows if (split_id(r) in hidden) == (split == "hidden")]


def pools(wanted: tuple[str, ...] | None = None):
    """(name, rows or why they cannot load) of every pool a run draws from: each corpus at each context it supports,
    named "corpus context" as corpora.items names it, and the agent tasks ("agent sessions", as sessions.run_cell)."""
    from evals import agent_replay
    from evals.infer_bench import corpora, graded, sessions
    names = [*corpora.SHORT, *(c for c in corpora.GRADED if graded.source(c) == c and c not in graded.UNSPLIT), *corpora.LONG]
    plan = [(c, x) for c in names if not wanted or c in wanted for x in corpora.contexts(c, tuple(corpora.CONTEXTS))]
    for corpus, context in plan + ([("agent", "sessions")] if not wanted or "agent" in wanted else []):
        try:
            rows = ([{**t, "id": t["task_id"]} for t in agent_replay.load_tasks(sessions.replay_dir("agent"))]
                    if corpus == "agent" else corpora.pool(corpus, context))
        except SystemExit as exc:
            rows = str(exc)
        yield f"{corpus} {context}", rows


def export(k: bytes, out: Path, corpora_wanted: tuple[str, ...] | None = None) -> dict:
    """Write the membership file of key k: every loadable pool's hidden split ids."""
    listed, skipped = {}, {}
    for name, rows in pools(corpora_wanted):
        if isinstance(rows, str):
            skipped[name] = rows
        else:
            listed[name] = sorted(hidden_ids(rows, k))
    out.write_text(json.dumps({"split_key": fingerprint(k), "share": SHARE, "pools": listed}, indent=1) + "\n")
    return {"pools": len(listed), "skipped": skipped}


def hidden_ids_cmd(args) -> int:
    if not (k := key()):
        raise SystemExit("infer-bench hidden-ids: needs the key: set HIBANA_INFER_BENCH_HIDDEN_KEY or _KEY_FILE")
    from evals.infer_bench.run import csv
    r = export(k, Path(args.out), csv(args.corpus) if args.corpus else None)
    for name, why in r["skipped"].items():
        print(f"hidden-ids: skipped {name}: {why}", flush=True)
    print(f"hidden-ids: {r['pools']} pools written to {args.out} (key {fingerprint(k)})")
    return 0


def add_parser(sub) -> None:
    h = sub.add_parser("hidden-ids", help="with the key: the membership file that lets keyless public runs skip the hidden share")
    h.add_argument("--out", required=True, help="the membership file to write (give it as HIBANA_INFER_BENCH_HIDDEN_IDS)")
    h.add_argument("--corpus", help="only these corpora (default: every corpus whose data is here)")
    h.set_defaults(fn=hidden_ids_cmd)
