"""Graded corpora beyond `sharar-eval run`'s four, with the prompts, caps and item order of the modules that grade
them on their own, so an infer-bench cell and a `sharar-eval accuracy`, `hard` or `tts` result on the same items compare:

- mbpp: accuracy_eval's MBPP (the 500-task test split, its three asserts), cap 768.
- mmlupro, gpqa: hard_eval's multiple choice ("Answer: <letter>"); MMLU-Pro is the first 100 of each of its 14
  categories in question-id order (1,400), GPQA Diamond its 198 questions with options shuffled per question; caps 4,096
  and 8,192. GPQA is gated: `sharar-eval datasets fetch` needs HF_TOKEN.
- ifeval, ifbench: hard_eval's instruction following (IFEval strict, IFBench loose, per prompt), cap 4,096.
- wmt: hard_eval's WMT24++ English into ten languages, the first 100 good-source segments of each (languages one after
  another, as hard_eval), scored by sentence chrF++ (0-100), cap 1,024.
- math500: MATH-500 with tts_eval's prompt (final answer in \\boxed{}), scored by the MATH normalization of the last
  boxed answer, cap 16,384: the reasoning corpus, thinking on unless --thinking says otherwise.
- multilingual: MGSM and WMT24++ prompts in turn, each with its languages in turn, at their caps. Speed only: a cell
  mixing a right/wrong task with a 0-100 one has no single score (grade mgsm and wmt on their own).
- mmlupro-think, mmlupro-sampled, gpqa-sampled: VARIANTS of the two, thinking on, capped at 16,384, greedy or sampled at
  SAMPLED; the mode is the variant's own, whatever --thinking and --sampling say. Greedy thinking-off tasks miss what an
  option does to sampled requests and to long reasoning. MMLU-Pro's categories in turn, so 280 requests are 20 of each.
- toolcall: the turns of agentperf-local's recorded agent sessions (evals/agent_replay.py) after which the recorded
  model called a tool, sent with their tools, the sessions in turn; right when the reply is a well-formed call
  (agent_traffic's check: an offered tool, arguments a JSON object holding the required parameters, finish_reason
  tool_calls, no tool-call markup in the text). Another model wrote the history, so the call itself is not compared
  with the recorded one. A turn falls on the side of the split its agent task does in the agent corpus.
"""
from __future__ import annotations

import json

SAMPLED = "1.0,0.95,20"  # T, top_p, top_k of the sampled variants, one law for every model
VARIANTS = {  # corpus -> (the corpus whose items and hidden split it takes, the spec fields its cells run with)
    "mmlupro-think": ("mmlupro", {"thinking": "on", "sampling": "greedy"}),
    "mmlupro-sampled": ("mmlupro", {"thinking": "on", "sampling": SAMPLED}),
    "gpqa-sampled": ("gpqa", {"thinking": "on", "sampling": SAMPLED}),
}
CORPORA = ("mbpp", "mmlupro", "gpqa", "ifeval", "ifbench", "wmt", "math500", "multilingual", "toolcall", "programs", "agent-turns",
           *VARIANTS)
UNGRADED = ("multilingual",)
UNSPLIT = ("agent-turns",)  # eight public sessions: a hidden fifth would be one or two
ABOUT = {"mbpp": "MBPP, as sharar-eval accuracy", "mmlupro": "MMLU-Pro, as sharar-eval hard",
         "gpqa": "GPQA Diamond, as sharar-eval hard (gated: HF_TOKEN)", "ifeval": "IFEval, as sharar-eval hard",
         "ifbench": "IFBench, as sharar-eval hard", "wmt": "WMT24++, chrF++ 0-100, as sharar-eval hard",
         "math500": "MATH-500, boxed answer, as sharar-eval tts", "multilingual": "MGSM and WMT24++ in turn, speed only",
         "toolcall": "agentperf-local turns sent with their tools, a well-formed call",
         "programs": "HumanEval and MBPP in turn", "agent-turns": "toolcall's turns, each session under one tag: the prefix cache",
         "mmlupro-think": "MMLU-Pro, greedy", "mmlupro-sampled": f"MMLU-Pro, sampled at {SAMPLED}",
         "gpqa-sampled": f"GPQA Diamond, sampled at {SAMPLED} (gated: HF_TOKEN)"}
THINKING = {"math500": "on", **{name: fields["thinking"] for name, (_, fields) in VARIANTS.items()}}  # corpus -> its thinking unless the spec sets one
THINK_CAP = 16384  # thinking on, replies run to thousands of tokens, and one capped inside its thinking scores wrong
TOOLCALL_CAP = 4096
TOOLCALL_TASKS = "agentperf-default-v1"


def need(files: list[str], hint: str = "") -> None:
    from evals.datasets import ROOT
    missing = [f for f in files if not (ROOT / f).exists()]
    if missing:
        raise SystemExit(f"infer-bench: {ROOT / missing[0]} is missing; run `sharar-eval datasets fetch`{hint}")


def source(corpus: str) -> str:
    """The corpus whose items this one sends: itself, but for a variant. Both share one hidden split."""
    return VARIANTS[corpus][0] if corpus in VARIANTS else corpus


def rows(corpus: str) -> list[dict]:
    """Every item of a corpus, in order: id, content (or messages and tools), max_tokens, and grade unless ungraded."""
    if corpus in VARIANTS:
        return [{**r, "max_tokens": THINK_CAP} for r in in_turn(rows(source(corpus)))]
    from evals import hard_eval
    if corpus == "mbpp":
        from evals import accuracy_eval as acc
        need(acc.TASKS["mbpp"][0])
        out = []
        for it in acc.mbpp_items():
            tests = "\n".join(it["test_list"])
            out.append({"id": f"mbpp:{it['task_id']}", "content": acc.MBPP_PREFIX + it["text"] + acc.MBPP_SUFFIX.format(tests=tests),
                        "max_tokens": acc.TASKS["mbpp"][1],
                        "grade": {"kind": "mbpp", "setup": it.get("test_setup_code") or "", "test": tests}})
        return out
    if corpus in ("mmlupro", "gpqa"):
        need(hard_eval.TASKS[corpus][0], " (GPQA is gated: set HF_TOKEN after accepting its terms on Hugging Face)"
             if corpus == "gpqa" else "")
        return [{"id": f"{corpus}:{it['id']}", "content": hard_eval.choice_prompt(it), "max_tokens": hard_eval.TASKS[corpus][1],
                 "grade": {"kind": "choice", "gold": it["gold"], "group": it["group"]}} for it in hard_eval.load(corpus)]
    if corpus in ("ifeval", "ifbench"):
        need(hard_eval.TASKS[corpus][0])
        return [{"id": f"{corpus}:{it['id']}", "content": it["prompt"], "max_tokens": hard_eval.TASKS[corpus][1],
                 "grade": {"kind": corpus, "prompt": it["prompt"], "instruction_id_list": it["instruction_id_list"],
                           "kwargs": it["kwargs"]}} for it in hard_eval.load(corpus)]
    if corpus == "wmt":
        need(hard_eval.TASKS["wmt"][0])
        return [{"id": f"wmt:{it['id']}", "content": wmt_prompt(it), "max_tokens": hard_eval.TASKS["wmt"][1],
                 "grade": {"kind": "chrf", "target": it["target"], "group": it["group"]}} for it in hard_eval.load("wmt")]
    if corpus == "math500":
        from evals import tts_eval
        need(["math500/test.jsonl"])
        items = [json.loads(line) for line in tts_eval.DATASET.read_text().splitlines() if line.strip()]
        return [{"id": f"math500:{it['unique_id']}", "content": tts_eval.PROMPT.format(problem=it["problem"]),
                 "max_tokens": THINK_CAP, "grade": {"kind": "math", "gold": it["answer"], "group": it["subject"]}}
                for it in items]
    if corpus == "multilingual":
        from evals.infer_bench import corpora
        mgsm, wmt = corpora.graded_rows("mgsm"), in_turn(rows("wmt"))
        both = [r for pair in zip(mgsm, wmt) for r in pair] + mgsm[len(wmt):] + wmt[len(mgsm):]
        return [{k: v for k, v in r.items() if k != "grade"} for r in both]
    if corpus == "toolcall":
        return toolcall_rows()
    if corpus == "agent-turns":
        return [{**r, "tag": r["grade"]["group"]} for r in toolcall_rows()]
    if corpus == "programs":
        from evals.infer_bench import corpora
        both = (corpora.graded_rows("humaneval"), rows("mbpp"))
        return [r[i] for i in range(max(map(len, both))) for r in both if i < len(r)]
    raise SystemExit(f"infer-bench: unknown corpus {corpus!r}")


def wmt_prompt(it: dict) -> str:
    from evals import hard_eval
    return (f"Translate the following English text into {hard_eval.WMT_LANGS[it['group']]}. Reply with the translation "
            f"only.\n\n{it['source']}")


def in_turn(items: list[dict]) -> list[dict]:
    """Items grouped by their grade's group taken one group after another, so any prefix covers the groups evenly."""
    by: dict[str, list[dict]] = {}
    for r in items:
        by.setdefault(r["grade"]["group"], []).append(r)
    return [g[i] for i in range(max(map(len, by.values()))) for g in by.values() if i < len(g)]


def toolcall_rows() -> list[dict]:
    from evals import agent_replay, datasets
    datasets.ensure(datasets.AGENTPERF_FILES)
    by_task = []
    for task in agent_replay.load_tasks(datasets.ROOT / "replay" / TOOLCALL_TASKS):
        turns = []
        for t in task["rows"]:
            if not t.get("recorded_tool_calls_after"):
                continue
            tools = {x["function"]["name"]: (x["function"].get("parameters") or {}).get("required", [])
                     for x in t["tools"] if "function" in x}
            turns.append({"id": f"toolcall:{t['turn_id']}", "split_id": t["task_id"], "messages": t["messages"], "tools": t["tools"],
                          "max_tokens": TOOLCALL_CAP, "grade": {"kind": "toolcall", "tools": tools, "group": t["task_id"]}})
        by_task.append(turns)
    return [ts[i] for i in range(max(map(len, by_task))) for ts in by_task if i < len(ts)]


# ---------------------------------------------------------------- scoring

def math_right(text: str, gold: str) -> bool:
    from evals import tts_eval
    pred = tts_eval.normalize(tts_eval.boxed(text))
    return pred is not None and pred == tts_eval.normalize(gold)


def toolcall_right(grade: dict, rec: dict) -> bool:
    """A well-formed call: agent_traffic's check finds no fault and at least one call."""
    import collections

    from evals import agent_traffic
    calls = rec.get("tool_calls") or []
    blocks = [{"type": "text", "text": (rec.get("reasoning") or "") + (rec.get("text") or "")}]
    blocks += [{"type": "tool_use", "name": c.get("name"), "args_text": c.get("arguments") or ""} for c in calls]
    req = {"tools": [{"function": {"name": name, "parameters": {"required": required}}}
                     for name, required in grade["tools"].items()]}
    counts, examples = collections.Counter(), collections.defaultdict(list)
    agent_traffic.check_response(req, {"blocks": blocks, "stop": rec.get("finish"), "error": None}, "", counts, examples)
    return bool(calls) and not any(counts[k] for k in agent_traffic.ANOMALIES)
