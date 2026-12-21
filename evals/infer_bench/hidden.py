"""The hidden split: a keyed share of every corpus that public runs never send, so an engine tuned on public numbers
cannot have been tuned on the items that decide its RSI objective.

An item is hidden when HMAC-SHA256(key, item id), read as a fraction of 2^64, falls under SHARE; a pool with no item
under it hides its lowest one, and a pool all under it keeps its highest public, so every split of a non-empty corpus
holds an item. The key is HIBANA_INFER_BENCH_HIDDEN_KEY, or the contents of the file HIBANA_INFER_BENCH_HIDDEN_KEY_FILE
(SHARAR_ also works, evals/env.py). Rotation is a new key per release: run.json records the key's fingerprint, never
the key, and the fingerprint is part of the spec hash, since another key sends other items.

Without a key there is no hidden split: `public` then sends every item (and says so), `hidden` refuses. Whoever holds
the key runs both splits; an agent improving the engine runs neither with it.
"""
from __future__ import annotations

import hashlib
import hmac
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


def position(k: bytes, item_id: str) -> float:
    return int.from_bytes(hmac.new(k, item_id.encode(), hashlib.sha256).digest()[:8], "big") / 2 ** 64


def select(rows: list[dict], split: str, k: bytes | None) -> list[dict]:
    """The rows of a corpus's pool on one side of the split, in pool order."""
    if split not in SPLITS:
        raise SystemExit(f"infer-bench: split {split!r} is not {' or '.join(SPLITS)}")
    if k is None:
        if split == "hidden":
            raise SystemExit("infer-bench: the hidden split needs its key: set HIBANA_INFER_BENCH_HIDDEN_KEY or "
                             "HIBANA_INFER_BENCH_HIDDEN_KEY_FILE")
        return rows
    pos = {r["id"]: position(k, r["id"]) for r in rows}
    hidden = {i for i, p in pos.items() if p < SHARE}
    if pos and not hidden:
        hidden = {min(pos, key=pos.get)}
    if pos and len(hidden) == len(pos) > 1:
        hidden.discard(max(pos, key=pos.get))
    return [r for r in rows if (r["id"] in hidden) == (split == "hidden")]
