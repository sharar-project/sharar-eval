"""The prompts of each corpus. Every request opens with its own tag, so no two requests of a run share a cached
prefix; two runs of one spec send the same tags, so the same prompts (run.py). A corpus's pool is split into public and hidden items (evals/infer_bench/hidden.py) before any
request is drawn from it.

- chat, code: 200 prompts each from pinned open datasets (evals/workloads/short_prompts_v1.json, made by prompts.py),
  capped at 256 and 1,024 tokens, natural stops. Context "short". At 200 the hidden split holds about 40 of each.
- prose, math: the 8 hand-written prompts per test of evals/speed/decode.py, capped at 1,024 and 768. Context "short".
- ruler: RULER v2's pinned sets (evals/ruler2.py; `sharar-eval ruler2 prepare --length N` makes a missing one), its 12
  tasks interleaved, at 8k / 16k / 32k / 64k / 128k / 256k (257,024 tokens: LENGTHS). Answers are short, so
  these cells are mostly prefill and the start of decode; each item keeps what grading needs.
- ruler-basic: RULER v2's two basic needle tasks alone, at 1k / 2k / 4k (made here, as `ruler2 prepare` makes them) and
  from the pinned sets above: one mix of tasks at every length, for a curve of accepted length against context.
- gsm8k, mgsm, humaneval: graded short corpora, the prompts and caps of evals/accuracy_eval.py (`sharar-eval run`'s
  tasks), items in file order (MGSM: the languages in turn), each request carrying what `infer-bench grade` needs.
- mbpp, mmlupro, gpqa, ifeval, ifbench, wmt, math500, multilingual, toolcall: evals/infer_bench/graded.py.
- code-long: CPython source from the pinned needle corpus (evals/long_context.py) cut to the context, then a request
  to walk through it, capped at 1,024 tokens: long decode at long context on real code.
- mrcr, longproc: OpenAI MRCR's multi-turn conversations at 8k-256k and LongProc's three procedural tasks at its
  output levels out0.5k / out2k / out8k, both graded (evals/infer_bench/longctx.py).
"""
from __future__ import annotations

import json
from functools import lru_cache
from pathlib import Path

from evals.infer_bench import graded, hidden
from evals.speed import decode

PROMPTS = json.loads((Path(__file__).parents[1] / "workloads" / "short_prompts_v1.json").read_text())
SHORT = {name: (PROMPTS.get(name) or decode.WORKLOADS[name][0], decode.WORKLOADS[name][1])
         for name in ("chat", "prose", "code", "math")}
GRADED = ("gsm8k", "mgsm", "humaneval", *graded.CORPORA)
LONG = ("ruler", "ruler-basic", "code-long", "mrcr", "longproc")
CONTEXTS = {"8k": 8192, "16k": 16384, "32k": 32768, "64k": 65536, "128k": 131072, "256k": 262144}
BASIC_CONTEXTS = {"1k": 1024, "2k": 2048, "4k": 4096}  # below RULER v2's sets, where only its two basic needle tasks fit
BASIC_TASKS = ("mk_niah_basic", "mv_niah_basic")
RULER_CONTEXTS = ("8k", "16k", "32k", "64k", "128k", "256k")
# Every long corpus's prompt budget. 256k is 5,120 tokens under 262,144, so the prompt, the chat template and the
# answer fit a 262,144-token window: at the full 262,144, Hibana refused every code-long 256k request (HTTP 400).
# RULER's 256k set takes over ten minutes to make (the first of its twelve tasks alone: 55 s).
LENGTHS = {**CONTEXTS, "256k": 257024}
WALKTHROUGH = ("\n\nWalk through the code above file by file: for each function or class, say what it does and how it "
               "is used. Be thorough.")
WALKTHROUGH_TOKENS = 1024


def known(corpus: str) -> bool:
    return corpus in SHORT or corpus in GRADED or corpus in LONG


def contexts(corpus: str, wanted: tuple[str, ...]) -> list[str]:
    """The cells' contexts for a corpus: "short" for a short corpus, else the wanted ones it supports."""
    if corpus in SHORT or corpus in GRADED:
        return ["short"]
    if corpus == "longproc":
        from evals.infer_bench import longctx
        return longctx.longproc_contexts(wanted)
    if corpus == "ruler-basic":
        return [c for c in wanted if c in BASIC_CONTEXTS or c in RULER_CONTEXTS]
    supported = RULER_CONTEXTS if corpus == "ruler" else tuple(CONTEXTS)
    return [c for c in wanted if c in supported]


def items(corpus: str, context: str, n: int | None, tag: str, split: str = "public") -> list[dict]:
    """n requests' items, cycling the split's share of the pool (n None: each of them once): id, the user message (tag
    first) or a whole conversation (`messages`: MRCR, toolcall), the output cap, and for graded corpora what grading
    needs. The split is applied here, so it holds for every corpus but graded.UNSPLIT. A row's own `tag` replaces its
    number: rows sharing one share their prefix."""
    rows = pool(corpus, context) if corpus in graded.UNSPLIT else hidden.select(pool(corpus, context), split, hidden.key(), f"{graded.source(corpus)} {context}")
    if not rows:
        raise SystemExit(f"infer-bench: corpus {corpus!r} at {context} has no {split} items")
    n = len(rows) if n is None else n
    return [tagged(rows[k % len(rows)], f"[request {tag}-{rows[k % len(rows)].get('tag', k)}]") for k in range(n)]


def pool(corpus: str, context: str) -> list[dict]:
    """Every item of a corpus at a context, untagged, in a fixed order."""
    if corpus in SHORT:
        prompts, cap = SHORT[corpus]
        return [{"id": f"{corpus}:{i}", "content": p, "max_tokens": cap} for i, p in enumerate(prompts)]
    if corpus in GRADED:
        return graded_rows(corpus)
    if corpus in ("ruler", "ruler-basic"):
        from evals import ruler2
        return [{"id": r["id"], "content": r["question"], "max_tokens": ruler2.MAX_TOKENS,
                 "grade": {"kind": "ruler2", "match": r["match"], "expected": r["expected"], "group": r["group"]}}
                for r in (ruler_rows(LENGTHS[context]) if corpus == "ruler" else basic_rows(context))]
    if corpus in ("mrcr", "longproc"):
        from evals.infer_bench import longctx
        return longctx.pool(corpus, context)
    if corpus == "code-long":
        slices = code_slices(LENGTHS[context] - WALKTHROUGH_TOKENS - 64)
        return [{"id": f"code-long:{i}", "content": f"\n{s}{WALKTHROUGH}", "max_tokens": WALKTHROUGH_TOKENS}
                for i, s in enumerate(slices)]
    raise SystemExit(f"infer-bench: unknown corpus {corpus!r}")


def tagged(row: dict, tag: str) -> dict:
    """The row with its tag before the first message; content opening with a newline (code-long) takes no space."""
    if "messages" in row:
        from evals import agent_replay
        return {**row, "messages": agent_replay.isolate(row["messages"], tag + " ")}
    sep = "" if row["content"][:1] == "\n" else " "
    return {**row, "content": f"{tag}{sep}{row['content']}"}


def thinking(corpus: str, wanted: str | None) -> str:
    """The thinking a cell sends: the spec's, else the corpus's own (math500: on), else off."""
    return wanted or graded.THINKING.get(corpus, "off")


@lru_cache(maxsize=None)
def graded_rows(corpus: str) -> list[dict]:
    if corpus in graded.CORPORA:
        return graded.rows(corpus)
    from evals import accuracy_eval as acc
    cap = acc.TASKS[corpus][1]
    missing = [f for f in acc.TASKS[corpus][0] if not (acc.ROOT / f).exists()]
    if missing:
        raise SystemExit(f"infer-bench: {missing[0]} is missing; run `sharar-eval datasets fetch`")
    if corpus == "gsm8k":
        return [{"id": f"gsm8k:{i}", "content": it["question"] + acc.GSM_SUFFIX, "max_tokens": cap,
                 "grade": {"kind": "number", "gold": acc.gsm_gold(it["answer"])}} for i, it in enumerate(acc.load("gsm8k"))]
    if corpus == "mgsm":
        by_lang: dict[str, list[dict]] = {}
        for it in acc.mgsm_items():
            by_lang.setdefault(it["lang"], []).append(it)
        rows = [by_lang[lang][i] for i in range(max(map(len, by_lang.values()))) for lang in acc.MGSM_LANGS
                if i < len(by_lang[lang])]  # the languages in turn: any prefix covers them evenly
        return [{"id": f"mgsm:{it['lang']}:{it['index']}", "content": it["question"] + acc.MGSM_SUFFIX, "max_tokens": cap,
                 "grade": {"kind": "number", "gold": it["answer"], "group": it["lang"]}} for it in rows]
    return [{"id": it["task_id"], "content": acc.HE_PREFIX + it["prompt"], "max_tokens": cap,
             "grade": {"kind": "humaneval", "prompt": it["prompt"], "test": it["test"], "entry_point": it["entry_point"]}}
            for it in acc.load("humaneval")]


@lru_cache(maxsize=None)
def ruler_rows(length: int) -> list[dict]:
    from evals import ruler2
    path = ruler2.DATA / f"ruler2-{length}.jsonl"
    if not path.exists():
        how = ("sharar-eval datasets fetch" if length in ruler2.LENGTHS.values()
               else f"sharar-eval ruler2 prepare --length {length}")
        raise SystemExit(f"infer-bench: {path} is missing; run `{how}`")
    # Line by line, newline="\n": the 256K set is 1.2 GB, and on a GB10 the client shares memory with the engine
    # (reading it whole tripled the peak). Not splitlines: the text holds U+2028.
    with open(path, encoding="utf-8", newline="\n") as f:
        return [json.loads(line) for line in f if line.strip()]


@lru_cache(maxsize=None)
def basic_rows(context: str) -> list[dict]:
    if context not in BASIC_CONTEXTS:
        return [r for r in ruler_rows(LENGTHS[context]) if r["group"] in BASIC_TASKS]
    import random

    from tokenizers import Tokenizer

    from evals import long_context, ruler2
    tok = Tokenizer.from_file(str(long_context.DEFAULT_TOKENIZER))
    made = {t: ruler2.gen_niah(ruler2.SUBTASKS[t][1], tok, BASIC_CONTEXTS[context], random.Random(42)) for t in BASIC_TASKS}
    return [{"id": f"{t}:{r['index']}", "group": t, "match": ruler2.SUBTASKS[t][2], **r}
            for pair in zip(*made.values()) for t, r in zip(BASIC_TASKS, pair)]


@lru_cache(maxsize=None)
def code_slices(tokens: int) -> list[str]:
    """Consecutive, non-overlapping slices of the corpus, each `tokens` long in the pinned tokenizer."""
    from tokenizers import Tokenizer

    from evals import long_context
    if not long_context.DEFAULT_CORPUS.exists():
        raise SystemExit(f"infer-bench: {long_context.DEFAULT_CORPUS} is missing; run `sharar-eval datasets fetch`")
    tok = Tokenizer.from_file(str(long_context.DEFAULT_TOKENIZER))
    ids = tok.encode(long_context.DEFAULT_CORPUS.read_text()).ids
    count = max(1, len(ids) // tokens)
    if len(ids) < tokens:
        raise SystemExit(f"infer-bench: the code corpus has {len(ids)} tokens, a {tokens}-token slice does not fit")
    return [tok.decode(ids[i * tokens:(i + 1) * tokens]) for i in range(count)]
