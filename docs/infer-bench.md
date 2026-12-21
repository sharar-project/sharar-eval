# infer-bench: a proposal, and what sharar-eval needs for it

infer-bench (SpeedBench v2) is a proposed benchmark suite for local inference engines: one runner that measures
speed, accuracy under lossy options and KV-cache behaviour with the same requests, on any engine that serves an
OpenAI-compatible API. It is built first for Hibana, inside sharar-eval (`sharar-eval infer-bench ...`), and widened to other
engines later.

This page is a living document. The [gap list](#what-sharar-eval-needs) at the end says, item by item, what exists,
what is partial and what is missing; update its status column as the work lands, and come back to it to see what is
not done or not good enough.

## Why

Many local engines are coming: Hibana, Strata, Basalt, vLLM, SGLang, llama.cpp, and engines that an agent builds from
a prompt such as "build me a serving engine for Qwen4-35B-A3B". They are compared on numbers that do not hold up in
use.

### 1. The corpus decides the speed

Most engines now speculate by default, so tokens per second depends on how predictable the text is. An engine can
post 193 tok/s on code and give under 100 tok/s in real use. NVIDIA's SPEED-Bench is the best common option, but:

- its corpus is narrow (Python, repository tasks);
- its throughput split covers prompts of 1K to 32K tokens only;
- it has no agentic tasks and no long-context tasks.

Past SPEED-Bench's range the drafter falls short. Across five models, accepted length (tau) on RULER and MRCR falls
15-43% between the drafter's trained range (2K) and 256K, and the pattern of the long-context task matters:
retrieval-heavy tasks (RULER, MRCR) and tasks where each decoded token attends to a different part of the context
(LongProc) behave differently.

### 2. Accuracy gates for lossy methods are weak

Some engines check a lossy optimization on a handful of samples and call it fine. There is no common standard for
how much evidence a lossy option needs, or for levels of rigor (a quick check, a basic gate, a hard gate).

### 3. KV-cache behaviour is untested

Benchmarks mostly send one request at a time, single turn. Multi-turn traffic at high concurrency has no standard:
SGLang and vLLM each use their own synthetic microbenchmarks. AgentX tests agent-shaped load but with random input,
so it cannot see speculative decoding.

### Goal

One suite that covers the pain points met while building Hibana (Sharar): lossless methods, lossy methods and
cross-engine comparison, and that can drive recursive self-improvement (RSI) of an engine without being gamed.

## Principles

1. **Real text only.** No random-token inputs: a drafter's speed depends on the text it drafts.
2. **Speculation is visible.** Report accepted length (tau) wherever the engine exposes it, next to tok/s.
3. **No speed figure without an accuracy level.** A speed number is quoted with the accuracy level its
   configuration passed, for example "142 tok/s @ L2", or "not graded".
4. **Paired, powered statistics.** Two runs are compared item by item, and every accuracy level states the smallest
   loss it can detect.
5. **Any engine over HTTP.** One required feature, optional extras, and a report that says "not exposed" where an
   extra is missing.
6. **Frozen, versioned, with a held-out split.** Workloads are pinned by hash. A hidden split rotates per release so
   an RSI loop cannot overfit the public one.

## Design

### One runner, one log

Every run is a **spec** and writes one **log**: for every request, its body, the streamed reply with each chunk's
arrival time, the usage counts and, where exposed, the speculation counters. Everything else is computed from the
log:

- **Speed** from the timings.
- **Quality** by grading the logged outputs after the run (`infer-bench grade`). Grading is a function over the log, not a
  run-time mode, so a speed run can always be graded later, and graders that execute code (HumanEval, SWE tasks) do
  not compete with the engine for the CPU while it is being timed.
- **Cache behaviour** from the usage counts and time to first token per turn.

The spec's hash names its log, so a baseline from main is run once per spec and reused by every candidate.

### The spec

| Field | Values | Notes |
|---|---|---|
| `corpus` | `code`, `chat`, `reasoning`, `multilingual`, `ruler`, `mrcr`, `longproc`, `recorded:<dir>` | [Corpora](#corpora) |
| `context` | `1k,4k,16k,64k,128k,256k` | Where the corpus allows |
| `dispatch` | `isolated`, `closed:N,...`, `sessions:S/N`, `poisson:rate` | [Dispatch](#dispatch) |
| `sampling` | `greedy`, `model-card`, `T,top_p,top_k`; `seeds=k` | Part of every cell's identity, since it moves tau |
| `output` | `natural`, `fixed:N` | `natural` by default; `fixed` only for equal-work cross-engine cells |
| `thinking` | `on`, `off`, an effort level | Checked by the pre-flight, not assumed |
| `measure` | `window`, `tau`, `ttft`, `cache`, `power`, `memory` | |
| `grade` | `none`, `L0`, `L1`, `L2`, `L3` | Applied after the run, over the log |
| `split` | `public`, `hidden` | |

Presets are saved specs; any field can be overridden on the command line.

### Dispatch

The only run-time choice that changes what the engine sees.

| Dispatch | Shape | Answers |
|---|---|---|
| `isolated` | A fresh prompt per request, the cache flushed (or a nonce) per cell | Speed per corpus and context length |
| `closed:N` | N requests in flight; a finished request's slot is refilled at once from the queue | Concurrency scaling |
| `sessions:S/N` | S open multi-turn conversations, N agents taking turns; idle conversations wait while others run | Cache behaviour under multi-turn load |
| `poisson:rate` | Open-loop arrivals | Tail latency under load |

### Speed in the steady-state window, with natural stops

Continuous batching refills a slot as soon as a request ends, so the GPU stays full while the queue holds more
requests than slots. The rate is measured only inside the steady-state window, when all N slots are busy: the ramp
and the drain tail are left out. With natural stops each engine generates what its model writes, and the report gives
the token rate while the GPU is full. Two conditions:

- the queue must hold more requests than slots, so the window lasts;
- with short answers (GSM8K) new prefills keep cutting into decode. That is realistic, but it is reported as
  "mixed steady-state", apart from decode-only cells.

Fixed-length output (`ignore_eos`) stays only for cross-engine cells that need equal work.

### The degeneration guard

Assuming quality is good cannot mean never looking at the outputs: with speculation, broken output is faster.
Repetitive or degenerate text is easy to draft, so tau and tok/s rise; text after a forced end-of-sequence is often
filler too. Every speed cell runs a cheap check on its outputs and is marked invalid, not reported, when it finds:

- empty replies, or replies ending far earlier than the same prompt's reply on a reference run;
- n-gram repetition, or a sharp drop in compression ratio;
- replies far longer than on the reference run;
- tau well above the reference run's for the cell.

### Sampling is an argument

Greedy by default for paired quality comparisons; `model-card` uses the checkpoint's own generation config. Sampled
runs take `seeds=k` and report quality as the mean over k seeds. An engine that ignores the per-request seed still
pairs by item, with more noise.

### Batch invariance

Same prompt, same configuration does not mean same output. Hibana is deterministic run to run, but greedy output can
change with batch shape, verification width or the drafter, because a few kernels change their arithmetic with the
number of rows (Hibana's `docs/operations.md`, "Numerical limits"); KV shared from the cache is equivalent, not
always bitwise equal (`docs/cache_design.md`). The README here records the same: at 4 streams a Hibana server is not
item-for-item repeatable, at 1 stream it is. Consequences:

- two configurations are compared only at the same dispatch;
- correctness under load or cache pressure is judged statistically (paired quality, loaded against unloaded), not by
  exact identity; exact identity applies only to an engine that claims batch invariance.

## Corpora

| Corpus | Source | Why |
|---|---|---|
| Code, repository completion | SPEED-Bench low entropy (RepoBench Python and Java, JetBrains Long Code Arena) | Easy to draft; where headline numbers come from |
| Code, editing and agents | Recorded agent sessions; open SWE trajectories | Diffs, file views and test logs |
| Chat and writing | SPEED-Bench qualitative categories; ShareGPT first turns | The general baseline |
| Reasoning, thinking on | Math and science prompts with thinking enabled | Where users spend their tokens |
| Multilingual | MGSM and WMT24++ prompts; SPEED-Bench multilingual | Drafters are weakest here |
| Long-context retrieval | RULER v2 (multi-key and multi-value needles, HotpotQA), MRCR | Where tau collapses |
| Long-context processing | LongProc | Each decoded token attends to a different part of the context |

Graded corpora are preferred for speed cells wherever one fits, so a speed run can be graded later at no cost.
Open SWE trajectories scale the agent replay but are off-policy (another model wrote the history), so they serve
cache and load measurements; on-policy agent speed comes from sessions recorded on the model under test or from live
agent runs.

## Accuracy levels

The half-width of a 95% interval on a paired difference is about 1.96 x sqrt(d / n), with n items and d the share
whose answer changed. With d = 5%: 164 items give +-3.4 points, 300 give +-2.5, 500 give +-2.0, 1,319 give +-1.2,
2,750 give +-0.8. Each level publishes the smallest loss it can detect, computed this way from its own d.

| Level | Contents | Cost (Flash-Next, 4 streams) |
|---|---|---|
| L0 | Distribution distance over HTTP (`top_logprobs`): KL divergence and argmax agreement on frozen prompts, per domain | Minutes; locates damage, decides nothing alone |
| L1 Quick | GSM8K first 300, HumanEval, MGSM 24 per language, needles at 16K and 64K | ~30 min |
| L2 Basic | Full GSM8K, MBPP, MGSM, plus MMLU-Pro and IFEval | ~4-6 h |
| L3 Hard | GPQA Diamond, RULER v2 at 32K and 128K, MRCR, LongProc, live agentic tasks | 1-2 days |

**Verdict** (from Hibana's `tools/lossy_gate.py`, moved here so any engine gets one): rejected when any task is
significantly worse (McNemar p < 0.05, more losses than wins) or the pooled loss exceeds 2.0 points, or the speed
gain does not clear the noise; otherwise passed at that level. A lossless claim must instead hold within its floor.
The gate escalates L1 -> L2 -> L3 while the result is close.

**Required tasks by kind of method:**

| Method | Must also pass |
|---|---|
| KV-cache quantization, sparse or approximate attention | The long-context tasks (RULER, MRCR, LongProc) |
| Weight quantization | The hard knowledge tasks (MMLU-Pro, GPQA) |
| Relaxed speculative acceptance | Thinking-on tasks |

## KV cache and multi-turn

- **Record, then replay.** `infer-bench record` is a proxy in front of the engine: a real agent (Claude Code, opencode,
  SWE-agent) runs on the model under test while the proxy logs every request, every streamed reply, the tool time
  between turns and the configuration. A recording on one engine replays on any engine serving the same model.
- **Working-set sweep.** Replay with the open conversations sized at 0.5x, 1x, 2x and 4x the engine's cache capacity.
- **Arrival.** Closed loop, Poisson, a population of users sharing one system prompt, and idle time between tool
  calls.
- **Report.** Cache hit rate, tokens recomputed, time to first token per turn (median and p99), throughput as the
  working set grows.
- **Correctness under pressure.** Quality of the graded sessions under load against the same sessions unloaded,
  paired ([batch invariance](#batch-invariance)).

## Presets: how it is used while building an engine

| Stage | You changed | Command | Time | Answers |
|---|---|---|---|---|
| Inner loop | A kernel or fusion | `infer-bench run --preset smoke` | ~5 min | Speed on code at 4K with 1 request; L0 within its floor |
| Speed | Anything, quality assumed | `infer-bench run --preset speed --grade none` | ~2-4 h | tok/s, TTFT and tau for every corpus x context (1K-256K) x concurrency (1-64), in the steady-state window, greedy and model-card; degenerate cells invalid |
| Drafter | The proposer or its training | `--preset drafter` (all corpora x 1K-256K x 1 request, tau) | ~1-2 h | Where tau drops, item by item against main |
| Scheduler | Batching or admission | `--preset scheduler` (`closed:1..64`, `poisson`; window, TTFT) | ~1 h | Steady-state throughput and tail latency |
| Cache | Eviction, offload, prefix sharing | `infer-bench record` once, then `--preset cache` (sessions at 0.5-4x capacity) | ~2-4 h | Hit rate, recompute, TTFT per turn, quality under pressure |
| Lossy option | Quantization, relaxed acceptance | `infer-bench gate --candidate ... --level auto` | 30 min to 2 days | Lossless, passed at a level, or rejected |
| Release | Everything | `--preset standard --engine E` | ~8-12 h | The scorecard, every speed cell badged by accuracy level |
| RSI loop | Whatever the agent changes | `--preset rsi --split hidden` | ~1 h | One JSON result: the objective and whether the gates passed |

```
sharar-eval infer-bench run --preset drafter --corpus mrcr --context 64k,256k --sampling model-card --seeds 3
sharar-eval infer-bench run --preset scheduler --corpus recorded:runs/rec/claude-code --dispatch sessions:64/16
sharar-eval infer-bench grade runs/x --level L2
sharar-eval infer-bench compare runs/main runs/x      # paired speed, tau and quality on the cells both runs have
```

## The scorecard

No single headline number. The scorecard is a fixed table of 8-10 headline cells, for example code at 4K with 1
request, reasoning at 16K, retrieval at 128K, and agent replay at 2x cache capacity with 16 agents, each with its
accuracy badge. For an RSI loop the objective is the geometric mean of the headline cells, gated on passing L2: an
agent cannot win by giving up accuracy or by tuning one corpus.

## The engine contract

| Feature | Needed for | Hibana | Fallback when missing |
|---|---|---|---|
| Chat completions, streaming, `usage` | Everything (the only required feature) | Yes | A shim for an engine without an OpenAI API |
| Thinking toggle | Thinking on or off | `chat_template_kwargs` | Serve the default and label it |
| Per-request `seed` | Sampled runs paired by item | Yes | Pair anyway, with more noise |
| `ignore_eos` | Fixed-work cells | Yes | Skip those cells |
| Cache flush | Clean cells | `/flush_cache` | A nonce per cell |
| `cached_tokens` | Cache metrics | `prompt_tokens_details.cached_tokens` | Infer from TTFT against a cold baseline |
| `logprobs` | L0 | **No** (not on its OpenAI routes) | Skip L0 |
| Speculation counters | tau | Server-wide `spec_stats` in `/get_server_info` (diff per cell); per request only on native `/generate` (`spec_accept_length`) | "Not exposed" |
| Power, memory | tok/J, peak memory | Not an engine feature | A per-platform sampler (`nvidia-smi`, `tegrastats`, `powermetrics`) |

Other engines need a registry entry (`evals/workloads/bench_v1.json` already has `openai`, `hibana`, `sglang`,
`vllm`, `llama.cpp`, `tensorfold`, `strata`) and, for tau, a small adapter pinned to the engine's version. A GGUF
4-bit build and an NVFP4 build of one model are different models: cross-engine speed is only fair beside each
engine's own accuracy level.

## What sharar-eval needs

Status: **exists** (usable as is), **partial** (a piece is there, the item is not done), **missing**.

### Runner and log

| # | Change | Status | Today |
|---|---|---|---|
| R1 | `infer-bench` command, the spec and its presets | partial | Built: `sharar-eval infer-bench run, grade, compare, record, report, list`, the spec and its hash, presets `smoke`, `speed`, `drafter`, `scheduler`, `cache`, `L1`, `L2` (`evals/infer_bench/`). Missing: `gate` (escalation), `poisson`; the other speed commands still exist beside it |
| R2 | One log format for every run (request, chunks with arrival times, usage, speculation counters), named by the spec's hash | partial | Built for `infer-bench`: `requests.jsonl` per cell (item id, prompt sha256, request fields, chunk times and sizes, reply, usage, finish) and `run.json` with the spec hash; a rerun resumes. Missing: the baseline cache keyed by spec hash, and the other commands' logs |
| R3 | Steady-state window with natural stops and slot refill | exists | `infer-bench`'s closed loop and window (`evals/infer_bench/metrics.py`): from every stream decoding to the first stream draining, tokens placed on chunks by their text; also the per-request decode rate. Run on a GB10 (Flash-Next `--fast`): at 4 in flight the steady rate matched 4x the per-request rate on short prompts |
| R4 | Dispatch: `isolated`, `closed`, `sessions`, `poisson` over any corpus | partial | `infer-bench`: `closed:N` over every corpus (a flush or a tag per request isolates), `sessions:S/N` over agent corpora. Missing: `poisson` |
| R5 | Sampling as an argument, recorded in every cell | partial | `infer-bench --sampling` (greedy, or T,top_p,top_k) with a per-item seed and `--seed`; in the spec hash. Missing: `model-card` (the checkpoint's generation config); the other commands keep their hard-coded presets |
| R6 | Degeneration guard on every speed cell | partial | `infer-bench` flags failed, empty and repetitive replies (zlib ratio under 0.10 on 400+ characters) and marks a cell invalid past 10% flagged. Missing: the checks against a reference run (early stops, long replies, tau far above) |
| R7 | Spec-hash baseline cache and `infer-bench compare` over speed, tau and quality | partial | `infer-bench compare BASE CAND`: per cell the steady and per-request speed ratios, tau of both, paired quality, pooled right/wrong and a verdict. Missing: finding a baseline by spec hash. Two runs of one configuration on a GB10 read speed ratios of 1.04-1.11 at 40-80 requests a cell: speed claims need repeats or larger cells |

### Corpora

| # | Change | Status | Today |
|---|---|---|---|
| C1 | Speed on RULER v2 prompts, and RULER at 256K | partial | `infer-bench --corpus ruler` times the pinned sets at 8k-128k and keeps what grading needs. Missing: 256K, and grading from the log |
| C2 | MRCR, graded and timed | missing | Not in sharar-eval or Hibana |
| C3 | LongProc, graded and timed | missing | Not in sharar-eval or Hibana |
| C4 | Long-context speed on more than one corpus | partial | `infer-bench --corpus code-long`: CPython slices at 8k-256k with a 1,024-token walkthrough, plus `ruler`. Still missing: MRCR and LongProc (C2, C3) |
| C5 | Speed with thinking on across corpora | partial | `warm-decode` defaults to thinking on; `bench` sends `enable_thinking: false` |
| C6 | Multilingual speed cells (MGSM, WMT24++ prompts) | partial | SPEED-Bench's multilingual category only |
| C7 | SPEED-Bench throughput past 32K | missing | 1K-32K, as SPEED-Bench ships it |
| C8 | Realistic prefill documents | partial | `bench`'s prefill documents use a 100-word vocabulary, which engines that reuse n-gram rows may prefill faster than prose |

### Accuracy

| # | Change | Status | Today |
|---|---|---|---|
| Q1 | Levels L1-L3 as named sets with stated power | partial | `infer-bench` presets `L1` (GSM8K 300, HumanEval 164, MGSM 264, RULER 16K/64K 24 each) and `L2` (all of GSM8K, HumanEval and MGSM, RULER 32K/128K 120 each), every item once at 4 in flight; `compare` prints the loss the run can see (the pooled interval's half-width). Missing: MMLU-Pro, GPQA, IFEval and the agentic tasks as infer-bench corpora, and L3 |
| Q2 | Verdict rules and escalation in sharar-eval | partial | `infer-bench compare`'s verdict: worse when a cell is significantly worse (p < 0.05, more losses than wins) or the pooled difference is below -2.0 points. Missing: the speed floor and the escalation L1 -> L2 -> L3 of Hibana's `lossy_gate.py` |
| Q3 | L0 distribution distance over HTTP | missing | Hibana's layer 1 runs in-process; Hibana's OpenAI routes have no `logprobs` (a Hibana change too) |
| Q4 | Required tasks by kind of method | missing | `--battery` is chosen by hand |
| Q5 | Grading from a log, after the run | partial | `infer-bench grade RUN` scores GSM8K, MGSM, HumanEval and RULER from the logged replies with `sharar-eval run`'s scorers, no server needed. Missing: the other tasks |
| Q6 | Tool-call correctness inside a level | partial | `tbench-claude-code` and `tbench-opencode` items carry `agent-traffic`'s check |

### KV cache and multi-turn

| # | Change | Status | Today |
|---|---|---|---|
| K1 | `infer-bench record`: a recording proxy that writes replayable sessions with tool time and configuration | partial | `infer-bench record proxy` (agent-traffic's proxy) and `record convert`, which groups OpenAI chat requests into conversations by their first two messages and writes an agentperf-format replay with output lengths and tool time. Missing: Anthropic Messages traffic (Claude Code), and the serving configuration in the replay |
| K2 | Replay of recorded sessions and open SWE trajectories at scale | partial | `infer-bench --corpus agent` (agentperf-local, 8 tasks, 168 turns) or `recorded:<dir>` at `sessions:S/N` (agent_replay's steady state, recorded output lengths). Missing: open SWE trajectories converted, and longer sessions |
| K3 | Working-set sweep against cache capacity | partial | The `cache` preset runs sessions:8/8, 32/8 and 64/8 and each cell reports its open context (p50); S is sized by hand. On Flash-Next 16 open sessions (about 289K tokens open) still read 91% from cache: its cache needs far more sessions to be pressed |
| K4 | Cache report: hit rate, recompute, TTFT per turn p50 and p99 | partial | `infer-bench` sessions cells report the cached share, TTFT p50 and p99 and the open context. Missing: tokens recomputed, per-turn curves |
| K5 | Correctness under pressure, paired | missing | `identity` checks exact output between two servers, which Hibana does not guarantee under load |

### Speculation, hardware, engines

| # | Change | Status | Today |
|---|---|---|---|
| E1 | tau in every cell | partial | `infer-bench`, `warm-decode` and `long-context` diff Hibana's `spec_stats` per cell or burst; `bench`, `suite` and `agent-replay` do not |
| E2 | tau adapters for SGLang, vLLM, llama.cpp | missing | |
| E3 | Power and memory samplers | missing | |
| E4 | More pre-flight checks: seed honoured, `logprobs`, prompt tokens against the pinned tokenizer, speculation counters, `cached_tokens` | partial | `check` has eight checks (thinking off, stream usage, `max_tokens`, `ignore_eos`, sampling parameters, three tool-call checks) |
| E5 | Engine registry | exists | `bench_v1.json` |

### Scorecard and RSI

| # | Change | Status | Today |
|---|---|---|---|
| S1 | Scorecard with headline cells and accuracy badges | missing | |
| S2 | Hidden split, rotated per release | missing | Workloads are pinned and public |
| S3 | RSI objective: one JSON result, gated | missing | |
| S4 | Versioned suite | exists | `bench_v1.json`, `efficiency_v1.json`, `h2h_v1.json`; a change makes a new version |

## Using what is built

```
sharar-eval infer-bench list                                                     # presets and corpora
sharar-eval infer-bench run --url URL --preset speed --engine hibana --engine-version V --out runs/ib/speed
sharar-eval infer-bench run --url URL --preset L1 --engine hibana --engine-version V --out runs/ib/l1-cand
sharar-eval infer-bench grade runs/ib/l1-cand                                    # no server needed
sharar-eval infer-bench compare runs/ib/l1-base runs/ib/l1-cand                  # speed, tau, paired quality, verdict
sharar-eval agent-traffic proxy --port 31100 --upstream URL --out rec/           # point an agent at :31100
sharar-eval infer-bench record convert rec/ --out replay/
sharar-eval infer-bench run --url URL --corpus recorded:replay/ --dispatch sessions:32/8 --out runs/ib/cache
```

Seen on a GB10 (Flash-Next `--fast`), which the design has to account for:

- tau depends on the corpus: 6.8 on the code prompts, 3.9 on chat, 9.1 on RULER at 8K, 5.1 on CPython at 128K.
- Short answers at long context mislead: RULER at 128K answers in a few tokens, so its steady rate is
  prefill (about 2 tok/s) while a request decodes at 98 tok/s; at 4 in flight, 128K prefills cut a request's decode
  to 3.5 tok/s.
- The same configuration twice gives speed ratios of 1.04-1.11 at 40-80 requests a cell, and a few graded items flip
  (batch invariance): read speed with repeats and quality only paired.

## Order of work

1. **Speed preset** (R1-R6, C1, C4, C5, E1 for Hibana): the runner, the log, the steady-state window, the guard,
   tau, and corpora to 256K including RULER prompts. *Built; run on a GB10.*
2. **Grading from the log and the levels** (Q1, Q2, Q4, Q5): L1-L3 with power and verdicts. *L1, L2, grade and
   compare built; L3, escalation and the hard tasks remain.*
3. **Record and cache preset** (K1-K5). *Record, convert, sessions dispatch and the cache preset built; K5 and
   Anthropic traffic remain.*
4. **Long-context corpora** (C2, C3) and L3.
5. **Scorecard and RSI** (S1-S3), then **other engines** (E2-E4) and **power** (E3).

## Open questions

- Which open SWE trajectory sets, and are their licenses usable?
- The headline cells: which 8-10, and their weights in the RSI objective.
- How the hidden split is kept and rotated, and who can run it.
- Whether L0 waits for `logprobs` in Hibana or uses native `/generate` first.
- Whether the existing speed commands are retired once `infer-bench` covers them, or kept as versioned protocols.
