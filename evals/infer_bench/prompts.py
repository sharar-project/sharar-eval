"""How evals/workloads/short_prompts_v1.json was made: infer-bench's chat and code pools, 200 prompts each.

    python -m evals.infer_bench.prompts OUT.json     # refetches the pinned sources; the same file, byte for byte

- chat: databricks-dolly-15k's human-written instructions that need no context, 50 of each of four categories in turn
  (an instruction filed under two categories is drawn for the first only).
- code: BigCodeBench's instruct prompts (Python, library use) and HumanEvalPack's instructions in C++, Go, Java,
  JavaScript and Rust, 100 and 20 of each, in turn; each asks for documentation and tests, so replies are long enough
  to time decoding.
Rows are drawn in the order of the sha256 of their text, so the draw depends on nothing else. The file is frozen: other
prompts make a v2.
"""
from __future__ import annotations

import hashlib
import io
import json
import sys
from pathlib import Path

HF = "https://huggingface.co/datasets"
DOLLY = f"{HF}/databricks/databricks-dolly-15k/resolve/bdd27f4d94b9c1f951818a7da7fd7aeea5dbff1a/databricks-dolly-15k.jsonl"
BIGCODEBENCH = f"{HF}/bigcode/bigcodebench/resolve/b74c0d0bf70d2c0bc459be537895cca163007f1a/data/v0.1.4-00000-of-00001.parquet"
PACK = f"{HF}/bigcode/humanevalpack/resolve/9a41762f73a8cb23bb5811b73d5aab164efcf378/{{}}/test-00000-of-00001.parquet"
CATEGORIES = ("open_qa", "general_qa", "brainstorming", "creative_writing")
LANGUAGES = ("cpp", "go", "java", "js", "rust")
CODE_SUFFIX = "\n\nDocument the code and include unit tests."


def draw(texts, n: int, taken=()) -> list[str]:
    unique = sorted(set(texts) - set(taken), key=lambda t: hashlib.sha256(t.encode()).hexdigest())
    if len(unique) < n:
        raise SystemExit(f"prompts: {len(unique)} candidates, {n} wanted")
    return unique[:n]


def in_turn(groups: list[list[str]]) -> list[str]:
    return [g[i] for i in range(max(map(len, groups))) for g in groups if i < len(g)]


def build() -> dict:
    import pyarrow.parquet as pq

    from evals.datasets import download
    dolly = [json.loads(x) for x in download(DOLLY).decode().split("\n") if x.strip()]
    chat: list[list[str]] = []
    for c in CATEGORIES:
        texts = (r["instruction"].strip() for r in dolly if r["category"] == c and not r["context"].strip())
        chat.append(draw((t for t in texts if 20 <= len(t) <= 600), 50, sum(chat, [])))
    table = lambda url, col: pq.read_table(io.BytesIO(download(url)), columns=[col]).column(col).to_pylist()  # noqa: E731
    python = draw((t.strip() for t in table(BIGCODEBENCH, "instruct_prompt")), 100)
    others = in_turn([draw((t.strip() for t in table(PACK.format(x), "instruction")), 20) for x in LANGUAGES])
    return {"version": "short-prompts-v1", "sources": {"chat": [DOLLY], "code": [BIGCODEBENCH, *(PACK.format(x) for x in LANGUAGES)]},
            "chat": in_turn(chat), "code": [t + CODE_SUFFIX for t in in_turn([python, others])]}


if __name__ == "__main__":
    Path(sys.argv[1]).write_text(json.dumps(build(), indent=1, ensure_ascii=False) + "\n")
