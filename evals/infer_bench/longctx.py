"""The long-context corpora MRCR and LongProc: their items for infer-bench and their graders, ported to score from the log.

- mrcr: OpenAI MRCR (openai/mrcr@f4c69fa, 2, 4 and 8 needles): a long synthetic conversation, sent as its own chat
  messages, ending in "prepend <code> to the k-th poem about tapirs". A context C holds the items whose prompt and
  answer count (C/2, C] tokens in the pinned tokenizer without the chat template (MRCR's own bins, in o200k tokens,
  have the same bounds; 8k also takes [4096, 8192]), the needle counts in turn. Graded by MRCR's rule: 0 unless the
  reply starts with the code, else difflib's SequenceMatcher ratio of the rest against the answer, as 0-100. Output
  capped at 2,048 tokens (the longest answer is 900).
- longproc: LongProc's rendered prompts (PrincetonPLI/LongProc@44680d4) for the three tasks that read a long input
  procedurally and are graded by a deterministic rule without running code: html_to_tsv (row-level F1 over the
  extracted table), path_traversal and tom_tracking (exact match of the whole trace). Its levels are output lengths,
  not input lengths, so its contexts are out0.5k, out2k and out8k (inputs, pinned tokenizer: html_to_tsv 12K / 22K
  / 37K median, up to 97K; path_traversal 1.7K / 4.8K / 13K; tom_tracking 2.2K / 2.7K / 4.6K); the tasks in turn,
  output capped at 1,024 / 4,096 / 12,288 tokens, above the longest reference in each. Not ported: pseudo_to_code
  (compiles and runs C++), countdown (its checker evals the reply) and travel_planning.

The graders follow LongProc's longproc_data.py and its evaluators at princeton-pli/LongProc@673ec4c (Apache-2.0,
THIRD_PARTY_NOTICES.md); html_to_tsv's table comparison is rewritten without pandas, with the same results.
"""
from __future__ import annotations

import csv
import json
import re
import string
from difflib import SequenceMatcher
from functools import lru_cache

from evals import datasets

MRCR_MAX_TOKENS = 2048
MRCR_CHARS = (2, 6)  # chars per token bounds for the cheap prefilter before counting (measured: 4.2-4.8)
LONGPROC_TASKS = ("html_to_tsv", "path_traversal", "tom_tracking")
LONGPROC_LEVELS = {"out0.5k": ("0.5k", 1024), "out2k": ("2k", 4096), "out8k": ("8k", 12288)}


def require(names: list[str]) -> None:
    missing = [n for n in names if not (datasets.ROOT / n).is_file()]
    if missing:
        raise SystemExit(f"infer-bench: {datasets.ROOT / missing[0]} is missing; run `sharar-eval datasets fetch`")


def longproc_contexts(wanted: tuple[str, ...]) -> list[str]:
    """The wanted LongProc levels, or all three when the wanted contexts name none (token contexts do not apply)."""
    return [c for c in wanted if c in LONGPROC_LEVELS] or list(LONGPROC_LEVELS)


def items(corpus: str, context: str, n: int, tag: str) -> list[dict]:
    rows = mrcr_rows(context_tokens(context)) if corpus == "mrcr" else longproc_rows(context)
    if not rows:
        raise SystemExit(f"infer-bench: no {corpus} items at {context}")
    return [tagged(rows[k % len(rows)], f"[request {tag}-{k}]") for k in range(n)]


def tagged(row: dict, tag: str) -> dict:
    if "messages" in row:
        first, *rest = row["messages"]
        return {**row, "messages": [{**first, "content": f"{tag} {first['content']}"}, *rest]}
    return {**row, "content": f"{tag} {row['content']}"}


def context_tokens(context: str) -> int:
    from evals.infer_bench import corpora
    return corpora.CONTEXTS[context]


# ---------------------------------------------------------------- MRCR

def mrcr_score(text: str, answer: str, prefix: str) -> float:
    if not text.startswith(prefix):
        return 0.0
    return 100.0 * SequenceMatcher(None, text.removeprefix(prefix), answer.removeprefix(prefix)).ratio()


def mrcr_item(row: dict, ident: str) -> dict:
    return {"id": ident, "messages": json.loads(row["prompt"]), "max_tokens": MRCR_MAX_TOKENS,
            "grade": {"kind": "mrcr", "prefix": row["random_string_to_prepend"], "answer": row["answer"],
                      "group": f"{row['n_needles']}needle"}}


def mrcr_bucket(rows: list[tuple[str, dict]], length: int, count) -> list[dict]:
    """Items of the (id, row) pairs whose prompt and answer count (length/2, length] tokens (8k: from 4096),
    the needle counts in turn so any prefix of a cell covers them evenly."""
    low = 4096 if length <= 8192 else length // 2
    by_needles: dict[int, list[dict]] = {}
    for ident, row in rows:
        if not MRCR_CHARS[0] * low <= row["n_chars"] <= MRCR_CHARS[1] * length:
            continue
        tokens = count([m["content"] for m in json.loads(row["prompt"])] + [row["answer"]])
        if (tokens >= low if length <= 8192 else tokens > low) and tokens <= length:
            by_needles.setdefault(row["n_needles"], []).append(mrcr_item(row, ident))
    groups = [by_needles[k] for k in sorted(by_needles)]
    return [g[i] for i in range(max(map(len, groups), default=0)) for g in groups if i < len(g)]


@lru_cache(maxsize=None)
def mrcr_rows(length: int) -> list[dict]:
    import pyarrow.parquet as pq
    from tokenizers import Tokenizer

    from evals import long_context
    names = datasets.MRCR_FILES
    require(names)
    if not long_context.DEFAULT_TOKENIZER.is_file():
        raise SystemExit(f"infer-bench: {long_context.DEFAULT_TOKENIZER} is missing; run `sharar-eval datasets fetch`")
    tok = Tokenizer.from_file(str(long_context.DEFAULT_TOKENIZER))

    def count(texts: list[str]) -> int:
        return sum(len(e.ids) for e in tok.encode_batch(texts, add_special_tokens=False))

    rows = []
    for name in names:  # one file at a time, filtered on read: the files hold prompts up to 1M tokens
        bound = MRCR_CHARS[1] * length
        kept = [i for i, c in enumerate(pq.read_table(datasets.ROOT / name, columns=["n_chars"])["n_chars"].to_pylist())
                if c <= bound]  # the filter keeps file order, so these are the kept rows' positions: stable ids
        table = pq.read_table(datasets.ROOT / name, filters=[("n_chars", "<=", bound)])
        stem = name.split("/")[1].removesuffix(".parquet")
        rows += [(f"mrcr:{stem}:{i}", r) for i, r in zip(kept, table.to_pylist(), strict=True)]
    return mrcr_bucket(rows, length, count)


# ---------------------------------------------------------------- LongProc

@lru_cache(maxsize=None)
def longproc_rows(context: str) -> list[dict]:
    import pyarrow.parquet as pq
    level, cap = LONGPROC_LEVELS[context]
    names = [f"longproc/{task}_{level}.parquet" for task in LONGPROC_TASKS]
    require(names)
    by_task = [[{"id": r["id"], "content": r["input_prompt"], "max_tokens": cap,
                 "grade": {"kind": "longproc", "task": task, "reference": r["reference_output"], "group": task}}
                for r in pq.read_table(datasets.ROOT / name, columns=["id", "input_prompt", "reference_output"]).to_pylist()]
               for task, name in zip(LONGPROC_TASKS, names)]
    return [t[i] for i in range(max(map(len, by_task))) for t in by_task if i < len(t)]


def longproc_score(task: str, text: str, reference: str) -> float:
    """The task's headline metric as 0-100: html_to_tsv's row F1, the other tasks' exact match."""
    if task == "html_to_tsv":
        return 100.0 * html_to_tsv(text, reference)
    if task == "path_traversal":
        return 100.0 * path_traversal(text, reference)
    if task == "tom_tracking":
        return 100.0 * tom_tracking(text, reference)
    raise ValueError(f"unknown LongProc task {task!r}")


def _extract_with_tag(response: str, tag: str) -> str | None:
    start, end = response.find(f"<{tag}>"), response.find(f"</{tag}>")
    if start == -1 or end == -1:
        return None
    return response[start + len(tag) + 2:end].strip()


def path_traversal(text: str, reference: str) -> float:
    route = _extract_with_tag(text, "Route")
    return 1.0 if route is not None and route.strip() == reference.strip() else 0.0


_TOM_WORDS = re.compile(r"\b(a|an|the|on|in|at|the|step|thinks|think|believes|believe|is|are|of|location|know|knows|belief)\b")


def _normalize_tom(s: str) -> str:
    s = "".join(ch for ch in s.lower() if ch not in string.punctuation and ch != "\u2019")
    return " ".join(_TOM_WORDS.sub(" ", s).split())


def _beliefs(text: str) -> list[str]:
    # upstream keeps lines that start with "-" once stripped, then reads only those that start with "-" unstripped
    lines = [line for line in text.splitlines() if line.strip().startswith("-")]
    beliefs = [_normalize_tom(line.split("-", 1)[1].strip()) for line in "\n".join(lines).strip().split("\n")
               if line.startswith("-")]
    return [b for b in beliefs if b]


def tom_tracking(text: str, reference: str) -> float:
    pred, gold = _beliefs(text), _beliefs(reference)
    return 1.0 if pred == gold else 0.0


_ARTICLES = re.compile(r"\b(a|an|the)\b", re.UNICODE)
_PUNCTUATION = set(string.punctuation)


def _normalize_cell(s: str) -> str:
    s = "".join(ch for ch in s.lower() if ch not in _PUNCTUATION)
    return " ".join(_ARTICLES.sub(" ", s).split()).replace(" ", "")


def _table(lines: list[str]) -> list[list[str]] | None:
    """Rows under the header, normalized; a short last line dropped, other malformed rows set to N/A; None when empty."""
    data = list(csv.reader(lines, delimiter="\t"))
    header, rows = data[0], data[1:]
    if not rows:
        return None
    if len(rows[-1]) != len(header):
        rows = rows[:-1]
    rows = [r if len(r) == len(header) else ["N/A"] * len(header) for r in rows]
    return [[_normalize_cell(c) for c in r] for r in rows] or None


def html_to_tsv(text: str, reference: str) -> float:
    """Row-level F1: a row counts when every column matches a row of the other table, in any order."""
    found = re.search(r"```tsv([\s\S]*)```", text)
    if found is not None:
        text = found.group(1).strip()
    else:
        text = (text.split("```tsv")[1] if "```tsv" in text else text).strip()
    try:
        gold, pred = _table(reference.strip().split("\n")), _table(text.strip().split("\n"))
    except (csv.Error, IndexError):
        return 0.0
    # upstream scores 0 where pandas raises: an empty table, or a column count that differs from the reference's
    if not gold or not pred or len(pred[0]) != len(gold[0]):
        return 0.0
    precision = sum(r in gold for r in pred) / len(pred)
    recall = sum(r in pred for r in gold) / len(gold)
    return 0.0 if precision + recall == 0 else 2 * precision * recall / (precision + recall)
