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

## The scored run

`--preset core` is the benchmark; every other preset is a diagnostic that says where time goes and never enters the
score. It holds to three rules.

- **Minimal.** Five tasks, one run, one number: code with one user (HumanEval and MBPP), math in eleven languages with
  four, sampled reasoning with four (MMLU-Pro, thinking on), a cold 32K prompt (RULER) and the turns of eight agent
  sessions open at once (the prefix cache).
- **Informative.** The score is how much sooner a question is answered than by a fixed reference (the geometric mean over a
  task's questions, then over the tasks), with its 95% interval, per task and in all. Accuracy on those same answers `holds`, is `worse`, or is `unclear` when the run is too
  small to rule out a loss of 2 points; only `holds` gives a score. The engine's settings that differ from the
  reference's are listed, and the memory it holds beside its KV pool.
- **Not hackable.** What each rule closes:

| Way to a higher number | Why it fails |
|---|---|
| Report more tokens than were sent | No token count enters the score |
| Write more easy text, or reason at length | Longer answers take longer |
| Answer carefully when graded, cut corners when timed | They are the same requests |
| Fail, drop or cut short the slow questions | A failed or missing request refuses the run; a cut answer is wrong |
| Average in a copy of a reference run | A task is worse only if it is against each reference run alone |
| Lose a little accuracy in each of many changes | The reference is fixed, so the losses add up against one 2-point limit |
| Pick a slow reference, or edit its log | `anchor` sets one per model, with the hash of its logs, and does not replace it |
| Change the engine between tasks | Its own account of its settings is read before and after |
| Tune on the items that count | They are the hidden split; the agent has the public one |

Three gaps are left. Memory is the engine's own account and is printed, not scored: read it before taking a gain. The datasets are public, so an engine could carry their answers: read the agent's diff. And the agent
turns are not split, as there are eight sessions, and are graded for a well-formed call only.

```
sharar-eval infer-bench run --url URL --preset core --split hidden --engine hibana --out runs/ib/ref1   # on `exact`; again into ref2
sharar-eval infer-bench anchor runs/ib/ref1 runs/ib/ref2
sharar-eval infer-bench run --url URL --preset core --split hidden --engine hibana --out runs/ib/x
sharar-eval infer-bench score runs/ib/x
```

Without someone to hold a key, freeze the engine, then draw one (`openssl rand -hex 24`), run the engine and `exact` on its hidden
split, and score them: nothing can have been tuned on questions chosen afterwards. Use a key once. It takes two hours, so it is for
a result to be claimed, not for each change. 3-bit Muse Glimmer, tuned over two rounds with the public split in view, read x1.47
[1.43, 1.52] and +0.0 points there, and x1.48 [1.43, 1.54] and +0.0 points [-1.4, +1.4] on a fresh split, which shared a fifth of its
split questions (and the agent turns) with the public one.

One number says whether a change is faster; what to serve is a choice between speed, accuracy and memory. `infer-bench
frontier RUN...` lists runs by all three and marks each that no other beats: more memory is fine where it buys speed or
accuracy. One run beats another when it is no worse in any of them as measured, and beyond the noise faster or more accurate, or
smaller by over 1 GiB. A run whose accuracy does not hold is never on the frontier, so speed cannot be bought with it. Mixed 3-bit
Muse Glimmer on a GB10, against the NVFP4 release at `exact`:

| | Run | As fast as the reference | Accuracy, points | GiB beside the KV pool |
|---|---|---|---|---|
| * | 3-bit, 36 of its 102 NVFP4 matrices in 3-bit too | x1.55 [1.50, 1.61] | -0.78 [-1.86, +0.30] | 33.9 |
| | 3-bit, all 102 in 3-bit | x1.52 [1.46, 1.58] | -1.04 [-2.23, +0.15], unclear | 33.4 |
| * | 3-bit, faster prefill: Hibana's `fast` | x1.49 [1.44, 1.54] | -0.26 [-1.34, +0.82] | 34.6 |
| * | 3-bit, tuned, relaxed acceptance | x1.47 [1.43, 1.52] | +0.00 [-0.95, +0.95] | 34.6 |
| * | NVFP4 with the same settings | x1.33 [1.28, 1.38] | +0.13 [-0.98, +1.24] | 23.5 |
| * | NVFP4, `exact` | reference | reference | 19.8 |
| | 3-bit, an earlier round, exact acceptance | x1.15 [1.12, 1.19] | -0.13 [-1.24, +0.98] | 35.1 |
| | 3-bit, untuned loader | x0.67 [0.65, 0.69] | -0.52 [-1.60, +0.56] | 19.5 |
| | BF16 | x0.35 [0.34, 0.36] | +0.00 [-1.02, +1.02] | 55.3 |

Being on the frontier is not a reason to serve a run. Scored against `fast`, the first row gains x1.04 [1.01, 1.08] and reads -0.5
points [-1.5, +0.5], and the damage check, which compares token by token, finds it further from the BF16 model on every greedy
task (regret 0.068, 0.072 and 0.103 nats against 0.061, 0.062 and 0.073). A small gain with every sign pointing to a loss stays out.

The counts in `evals/workloads/core_v1.json` come from three runs of Flash-Next on a GB10, `exact` twice and `fast`:

- Two `exact` runs are not alike: with four requests in flight 6% of the answers changed between right and wrong, with one
  none did, and the length of a sampled reasoning differs as much between them as between `exact` and `fast`. So the reference
  is two runs, whose times and marks are averaged. It is made once, so only a candidate's own time slows an iteration.
- Reasoning took about 60 of `fast`'s 80 minutes and gave a quarter of the answers. At 60 questions instead of 230, with more of
  the cheap ones, a run took 31 minutes on `fast` and 67-71 on `exact`.
- At these counts a second `exact` run `holds` against the first (+0.4 points [-1.1, +1.9]) at x1.02 [0.99, 1.05]; redrawn
  from the logged answers it does so 3 times in 4. `fast` reads x1.84 [1.76, 1.94], as at the larger counts. A method that truly loses a point is a coin toss: rule it in or out with a level below.
- A task's speed is the mean over questions, not the ratio of its total seconds, which hung on a few long reasonings: between
  two `exact` runs the total read reasoning x1.07 +- 0.19 and the whole score [0.94, 1.09]. On Muse Glimmer the whole
  interval shrank from about +-5% to +-3%, and a change that sped up only the math (x1.14) no longer read x1.00 in all.
  One reasoning in sixty that runs ten times as long now costs its task 4%, so look at the token ratio beside it.
- One reference run is not enough for accuracy either: 3-bit Muse Glimmer against NVFP4 read -1.4
  points (`worse`) with both drafting 7 tokens and -0.5 (`holds`) with both drafting 15.

### Before it: the damage check

`infer-bench damage` rejects a bad lossy option in about 8 minutes, server start included, so that the scored run is spent on
the others. It never passes one: likely text can still be wrong.

```
sharar-eval infer-bench run --url URL --preset damage --engine hibana --out runs/ib/d    # then stop the server
sharar-eval infer-bench damage runs/ib/d --hibana PATH_OF_A_CLEAN_HIBANA_CHECKOUT
```

The lossy engine writes 100 replies. An `exact` engine from a checkout the agent does not edit reads their text and says, for
each token, whether it is its own first choice there (top-1 agreement) and how much less likely than that choice it is
(regret, in nats). Nothing the lossy engine reports about itself is read. Flash-Next on a GB10, one server start each:

| Acceptance rule | Agreement, math / code | Regret, math / code | Points, math (400) / code (100) | Verdict |
|---|---|---|---|---|
| `exact` | 98.0% / 98.7% | 0.01 / 0.00 | reference | not rejected |
| `fast` (3:2, s 0.5) | 92.4% / 97.2% | 0.10 / 0.04 | +0.8 / -6 | not rejected |
| 4:4, s 1 | 88.6% / 94.3% | 0.20 / 0.09 | -2.5 / -9 | rejected |
| 8:8, s 2 | 86.1% / 90.6% | 0.31 / 0.23 | -33 / -28 | rejected |

A run is rejected when a greedy task's regret is above 0.15 with its whole 95% interval. The limit was set on this table: one
model and one kind of loss, so check it again on another model, or on an option that is not an acceptance rule. Sampled
reasoning has its own measures (surprise, tokens `exact` could not have sampled), which did not tell the last three rows
apart and decide nothing.

## The performance part

`infer-bench run --size quick|full`, then `infer-bench perf RUN [RUN...] --reference REF [--gate GATE]`. It answers two
questions: how fast is the engine on each kind of text, and what does it give many agents at once. The first explains
the second; the second is what an improving agent optimizes.

**The speed table.** One request at a time: decode tok/s, seconds to the first token and accepted length, with the
decoded tokens it was read over, for chat, code and math (thinking on, sampled), CPython, RULER v2, MRCR and LongProc
(greedy, thinking off), the long ones to 64K (quick) or 256K (full), and for one coding agent. The best and the worst
line are named beside each other, since a headline is usually the best one.

**The frontier.** Coding-agent sessions replayed by 1, 4 and 16 agents (full: also 64) in a closed loop, after AgentX:
agents join 25-75% into a session and are warmed up first. Each number of agents gives a point: output tokens a second
over all agents, against the speed the slowest tenth of the agents get over whole turns: tokens, thinking included, over the time from the request to the last token. A queue shows there. The time to the first token and the decode rate alone are shown beside it and decide nothing. Unlike AgentX the text is real and the
engine drafts for itself, so accepted length is measured.

The sessions are 64 Claude Code sessions of NVIDIA's Open-SWE-Traces (CC-BY-4.0), 64 repositories, written by
Qwen3.8-Flash-Next with thinking on: a median of 70 turns, ending at 91K tokens (174K at most); the scored turns' prompts
are about 60K tokens at the median, their replies about 330. Turns run as the model would answer them: thinking on, sampled at the publishers' settings,
stopping by themselves.

**The same turns at every load.** `agents:N/4q` scores four fixed turns of every session, one from each quarter of its
context, whatever N is; `agents:1/2q` takes two of those four, for a load that would take too long. The conversation before a turn is
loaded into the cache first, and nothing of the turn itself is: its new text carries a mark of its own. N agents then start
together, a little apart, and keep working until the round's last scored turn is done. There are never more agents than
sessions. This is for comparing loads, sets of sessions or launches; `agents:N/T` stays the cheaper choice for an engine
against its reference.

Agents sample as Qwen's models are meant to (temperature 1, top_p 0.95, top_k 20). For another model give `--sampling
model-card`, which takes its own settings from its generation config.

**Copying or writing.** A drafter gains most where a reply repeats its context, and an n-gram lookup gets that without a
model. Where the engine reports its draft rounds (Hibana's traces: start it with `HIBANA_TRACES=DIR`, run with
`--engine-traces DIR`; vLLM: run with `--token-ids`), the one-agent line is followed by the accepted length on copied tokens and on new ones, for
thinking and for the rest of the reply, each beside what the lookup alone would reach on the same tokens. A token is
copied when the lookup names it. A gain on copied tokens alone is copying; a lookup alone stays at 1.03 to 1.05 on new
ones, and adding a perfect one to a learned drafter moved its new-token number by 0.1% (simulated on 1,300 logged
replies of Flash-Next and Muse).

New does not mean hard: a learned drafter names 53% of the new tokens of sampled thinking and 88% of GSM8K's.

**Three kinds of session.** `gather --kind new|mixed|copied` sets the work the user asks for, as SPEED-Bench's categories
do: designs, explanations and self-contained new modules; a developer's day from an issue on (the default); or files
rewritten, moved and renamed with their text kept. The kind is the session's level, and it comes from the work alone: no measurement
accepts, drops or relabels a session. `perf` reports each kind apart, with the share of its text that copies the context and
the accepted length beside it as a description. Give the three sets to one run: `--corpus
traces:SET_NEW,traces:SET_MIXED,traces:SET_COPIED`.

Sessions or turns could not be sorted into levels afterwards: eight mixed sessions on Qwen4 all copied 31% to 40%, the 64 public
ones 25% to 40%, and turns under 30% hold a third of all copied tokens.

**With pauses.** `agents:N/Tp` keeps the silence between turns, for sets that hold it: a tool's own seconds as recorded, and a
person's reading and typing. The model that plays the user answers at once, so a person's pause is drawn from what TraceLab
measured over 52 users of Claude Code and Codex (arXiv 2606.30560: median 1.4 minutes, a tenth over 20.6), the same for a turn in every run
and 5 minutes at most. Many agents are then open at once and few are waiting for a reply, so their contexts compete for the cache.
Throughput counts the pauses; the agents' speed and the number against the reference leave them out, as no engine can shorten them.

**A part of a set.** `traces:SET@new@1k-8k` replays one kind and the sessions of some lengths (`gather --each`). With `new`, `mixed` and
`copied` at `1k-8k`, `16k-32k` and `64k-128k` that is nine frontiers, which say where a gain comes from. Against a reference, `perf` also gives the
speedup on each kind and each band of lengths within a mixed load, with its interval: only when one part is clearly ahead and another clearly
behind does the order of the two engines depend on the mix.

**Sessions for a model.** `infer-bench gather --url URL --out SET --python PYTHON3.10` makes a set with the model that is
served: Claude Code works on real repositories (`projects.json`: the commit before an issue's fix), and the same model,
or `--user-url`'s, plays the user. It sees the agent's closing messages and the changed files, and writes each next message
from them: an extension, a correction, something new to write, a question, a change of mind, in seeded proportions. One
piece of work goes on until a prompt reaches 235K tokens or the agent has filled its window (Claude Code keeps
about 23K of 256K free), without compaction. The set is pinned by its
manifest, which has each session's copied share, and replayed with `--corpus traces:SET --dispatch agents:N/T`.

The agent runs in a sandbox (`sandbox.py`): Landlock, or bubblewrap on a kernel without Landlock's network rules (before
Linux 6.12). It writes to its own directory only and reaches only the recording proxy. `gather` tries the sandbox with files, a
process and ports outside it first and refuses to start when anything gets through; `python evals/infer_bench/sandbox.py
--test` asks the same question alone.

`--prepare` only clones and installs, and names every repository that fails. No compiler is used even where there is one, so
that each machine gets the same environments; every task in `projects.json` installs that way.

A model that cannot turn its thinking off plays the user with `--user-effort low`; `--user-thinking-tokens` is the room for
that thinking, apart from the message's. On several machines, give each `--shard I/N` and one shared `--out`, then run once with
`--write`: the set takes the first `--sessions` recordings that reached the length, in the order of `projects.json`.

**Sessions at every length.** `gather --each N` makes N sessions that end at each of 1K, 2K, 4K ... 128K tokens, the three
kinds in equal parts (`lengths.py`). A session is recorded at its own length, not cut from a longer one: it stops at the first
prompt that does not fit. Claude Code's own prompt and tools take 5.2K to 5.5K tokens, so 1K to 8K are plain chats: a developer and
an assistant without tools, with code of a real repository pasted into the messages. 32K to 128K are Claude Code, and 16K is half
of each, to tell what the length changes from what the setting changes. A chat has no tool calls and almost no fixed prompt, and
the thinking of earlier replies is not sent back, which Claude Code does. Each session has a repository and an issue of its own
(400 for `--each 50`), and no two messages of `new` sessions are given the same form and subject.

The plan depends on N alone, and `--first 24` is one session of each length and kind. `--shard I/M` records a part of it with every
length in it; parts are independent, share one `--out`, and one that was stopped goes on where it was when started again. `--write` makes the set
and a table of what each length and kind has. A session that stops under 70% of its length or fails is recorded again, and so is a `new` or `copied` one in which nothing
asked for was done yet; a `mixed` one may stop within a fix. Each has three tries, the failed ones stay in `SET/failed`, and the
table says why they failed. Thinking does not count towards a chat's length, but it is part of the replies that are replayed and timed. The copied share is shown and decides nothing.
`reply` is that share outside the thinking, and `from before` leaves out what the thinking of the same turn holds: a model that drafts
its answer there and then writes it out copies itself, even in new work. Drafters gain from that, so the runs keep it, and a gain on
`new` can come from it.

**One number.** At each number of agents, the reference's seconds for the recorded replies over the run's: the waits for
first tokens plus the recorded tokens at the rate the engine wrote its own, over the same turns; over the loads, the geometric mean. N agents that always wait for a reply share a throughput of N times the speed each
of them sees, so the logarithm of this number is the mean distance between the two frontiers along those lines. Several
settings of one engine may be given: at each load the best one counts, which is what a frontier is.

**Memory is a cap, not an axis.** An engine may hold 110 GiB of a GB10's 121.7 at its peak while the cells run, all of
it together: weights, second copies of them, drafter, K/V cache, buffers. Below the cap memory is free to trade for speed; a point above it does
not count. It is read from outside, alike for every engine: what the NVIDIA driver charges to each GPU process, plus
the host memory of the server's processes that the system cannot take back (give `--engine-pid`, the server's top
process, when it runs in several). The most seen so far is 107 GiB (Flash-Next `fast`). Where the driver does not say, there is a speedup and no score.

**Quality is a gate.** Without a passing `--gate` for the configuration, `score` is null and only `speedup` is printed.

| Way to a higher number | Why it fails |
|---|---|
| Write longer or shorter replies | A turn is charged for its recorded length, at the pace the engine wrote; how long the replies ran is printed beside |
| Report tokens that were not sent | The client counts characters: fewer than 1.5 a reported token makes the cell invalid |
| Hold the first token back to raise the decode rate | The wait is charged whole; what is left to gain is how far replies fall short of the recorded ones |
| Serve the easy agents and starve one | Every agent's scored turns count, however long they take, and the others keep working meanwhile |
| Stretch one end of the curve | The loads are the spec's, each with the same weight |
| Get easier turns by being faster | The scored turns are fixed before the run |
| Hold more memory | Free below the cap, not counted above it |

What it cannot see yet: `--reference` is given by hand, not pinned as `anchor` pins the scored run's; the public
sessions end below 256K, hold one request from a person and are Flash-Next's, which another model would not have written
(`gather` is for that; no gathered set is pinned yet); the sizes do not replay pauses yet (`agents:N/Tp` does); and the interval covers which turns were drawn, not the
difference between two launches.

## Principles

1. **Real text only.** No random-token inputs: a drafter's speed depends on the text it drafts.
2. **Speculation is visible.** Report accepted length (tau) wherever the engine exposes it, next to tok/s.
3. **No speed figure without an accuracy level.** A speed number is quoted with the accuracy level its
   configuration passed, for example "142 tok/s @ L2", or "not graded".
4. **Paired, powered statistics.** Two runs are compared item by item, and every accuracy level states the loss it
   detects 80% of the time.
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

Every prompt opens with a tag, so no two requests of a run share a cached prefix. vLLM can only be flushed
(`/reset_prefix_cache`) when it is started with `VLLM_SERVER_DEV_MODE=1`. On an engine whose cache can be flushed
the tag comes from the spec's hash: a baseline and a candidate send identical prompts, and an answer that flips is the
engine's doing. Without a flush the tag comes from the clock; `gate` then hands the baseline's tag to a candidate on
another server, and `compare` and `gate` say when two runs' prompts differ.

The spec's hash names its log, so a baseline from main is run once per spec and reused by every candidate.

### The spec

| Field | Values | Notes |
|---|---|---|
| `corpus` | `code`, `chat`, `reasoning`, `multilingual`, `ruler`, `mrcr`, `longproc`, `recorded:<dir>` | [Corpora](#corpora) |
| `context` | `1k,4k,16k,64k,128k,256k` | Where the corpus allows |
| `dispatch` | `isolated`, `closed:N,...`, `sessions:S/N` or `sessions:Fx/N`, `poisson:RATE[/MAX]` | [Dispatch](#dispatch) |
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
| `agents:N/T` | N agents replaying recorded sessions with their tool time, T scored turns each | [The frontier](#the-performance-part) |
| `closed:N` | N requests in flight; a finished request's slot is refilled at once from the queue | Concurrency scaling |
| `sessions:S/N` | S open multi-turn conversations, N agents taking turns; idle conversations wait while others run; `sessions:Fx/N` sizes S at F x the cache capacity | Cache behaviour under multi-turn load |
| `poisson:RATE[/MAX]` | Open-loop arrivals, seeded, at most MAX in flight | Tail latency under load |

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
| Code, short requests | 200 prompts of BigCodeBench (Python) and HumanEvalPack (C++, Go, Java, JavaScript, Rust) (`short_prompts_v1.json`) | The headline code cell |
| Code, repository completion | SPEED-Bench low entropy (RepoBench Python and Java, JetBrains Long Code Arena) | Easy to draft; where headline numbers come from |
| Code, editing and agents | Recorded agent sessions; open SWE trajectories | Diffs, file views and test logs |
| Chat and writing | 200 human-written Dolly prompts (`short_prompts_v1.json`); SPEED-Bench qualitative categories; ShareGPT first turns | The general baseline |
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
2,750 give +-0.8. A true loss of that size is significant only half the time; one of about 2.8 x sqrt(d / n) (1.43x
the half-width) is significant 80% of the time. Each level publishes that 80%-power loss over its own pool (`list` at
d = 5%, `compare` at the d it observed); the lossless floor stays the interval half-width.

| Level | Contents | Cost (Flash-Next, 4 streams) |
|---|---|---|
| L0 | Distribution distance over HTTP (`top_logprobs`): KL divergence and argmax agreement on frozen prompts, per domain | Minutes; locates damage, decides nothing alone |
| L1 Quick | GSM8K first 300, HumanEval, MGSM 24 per language, needles at 16K and 64K | 26 min |
| L2 Basic | Full GSM8K, MBPP, MGSM, plus MMLU-Pro and IFEval; 280 MMLU-Pro items thinking on, greedy and again sampled | ~4-6 h, and the two thinking-on tasks (not yet timed) |
| L3 Hard | GPQA Diamond, thinking off greedy and thinking on sampled, RULER v2 at 32K and 128K, MRCR, LongProc, live agentic tasks | 1-2 days |

**Verdict** (from Hibana's `tools/lossy_gate.py`, moved here so any engine gets one): rejected when any task is
significantly worse (McNemar p < 0.05, more losses than wins) or the pooled loss exceeds 2.0 points, or the speed
gain does not clear the noise; otherwise passed at that level. A lossless claim must instead hold within its floor.
The gate escalates L1 -> L2 -> L3 while the result is close, and with `--min-level L2` (what an RSI objective needs)
runs L2 even after a decisive L1 unless L1 rejected.

**Output length.** A quantized model may write more, above all while it reasons, and then a higher tok/s buys less than
it says. `compare` pairs the tokens each run spent on the same items and prints the ratio with its 95% interval, the
thinking's part of them and the replies that hit the cap, per cell and over the right/wrong cells. When the answers are
significantly longer, `gate` divides the speed gain by that ratio before holding it to the floor, so the option is judged
by the time an answer takes, and names the cells that grew. Shorter answers earn nothing. The pooled ratio weighs every
right/wrong cell alike, so growth in the thinking-on cells alone shows mostly in their own lines.

**Required tasks by kind of method:**

| Method | Must also pass |
|---|---|
| KV-cache quantization, sparse or approximate attention | The long-context tasks (RULER, MRCR, LongProc) |
| Weight quantization | The hard knowledge tasks (MMLU-Pro, GPQA) |
| Relaxed speculative acceptance | Thinking-on tasks, greedy and sampled: MATH-500, MMLU-Pro 280 (both ways), GPQA (sampled) |

Sampled requests go through another acceptance rule than greedy ones (Hibana's `accept_soft` against `accept_top_k`), so
a gate that sends only greedy requests says nothing about them. Hibana's own losses there appeared on GPQA sampled and
MMLU-Pro greedy, both thinking on (its `docs/inkling.md`). L1 has neither kind: a relaxed-acceptance option needs
`--method relaxed-acceptance` at L1, or L2. The sampled variants use T 1.0, top-p 0.95, top-k 20 and a seed per item.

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
| Inner loop | A kernel or fusion | `infer-bench run --preset smoke` (code and chat, 1 and 4 in flight) | 2 min | Speed and tau on short prompts; `l0` where the engine has `logprobs` |
| RSI inner loop | Whatever the agent changes | `--preset quick` (nine headline cells at shorter contexts), or `rsi-quick` on the hidden split, then `infer-bench rsi RUN --gate GATE` | ~18 min | The headline objective, gated at L1; confirm at L2 with `standard` or `rsi` before accepting a change |
| Speed | Anything, quality assumed | `infer-bench run --preset speed --reference RUN` | ~2-4 h | tok/s, TTFT and tau for every corpus x context (8K-128K) x concurrency (1-16), in the steady-state window; degenerate cells invalid, also against main's run |
| Drafter | The proposer or its training | `--preset drafter` (code, math, RULER, CPython x 8K-128K x 1 request, tau) | 30 min | Where tau drops, cell by cell against main |
| Long context | Attention, KV layout | `--preset long` (RULER, CPython, MRCR, LongProc at 8K-256K, 1 request) | 70 min | tok/s, TTFT and tau at long context; graded afterwards |
| Scheduler | Batching or admission | `--preset scheduler` (`closed:1..64`), then `--dispatch poisson:RATE/MAX` | 15 min | Steady-state throughput and tail latency |
| Cache | Eviction, offload, prefix sharing | `infer-bench record` once, then `--preset cache` (sessions at 0.5-4x capacity) and `--preset pressure` | ~2-4 h | Hit rate, recompute, TTFT per turn, quality under load |
| Lossy option | Quantization, relaxed acceptance | `infer-bench gate --url BASE --candidate-url CAND --method M --level auto` | 30 min to 2 days | Lossless, passed at a level, rejected or incomplete |
| Release | Everything | `--preset standard --engine E`, then `infer-bench scorecard RUN --gate GATE` | ~46 min, and the gate's own time | The scorecard, every headline cell badged by accuracy level |
| RSI loop | Whatever the agent changes | `--preset rsi` (the headline cells on the hidden split), then `infer-bench rsi RUN --gate GATE` | ~46 min | One JSON result: the objective and whether the gates passed |

```
sharar-eval infer-bench run --url URL --preset drafter --corpus mrcr --context 64k,256k --sampling model-card --out runs/x
sharar-eval infer-bench run --url URL --corpus recorded:runs/rec/claude-code --dispatch sessions:2x/16 --out runs/y
sharar-eval infer-bench grade runs/x
sharar-eval infer-bench compare runs/main runs/x      # paired speed, tau and quality on the cells both runs have
```

The times without a `~` are measured: Flash-Next `--fast` on one GB10 (the scheduler on `--throughput`), 8 requests a
cell at 1 in flight. RULER and CPython at 256K take 12-13 minutes a cell. Of the hard corpora at 4 in flight, MBPP
takes 6 minutes, IFEval 15, GPQA 39 and MMLU-Pro 95; grading all four takes seconds.

## The scorecard

No single headline number. The scorecard is a fixed table of 8-10 headline cells, each with its accuracy badge.
`evals/workloads/headline_v2.json` holds nine, weight 1 each: code with 1 request, chat at 4, MATH-500 with thinking
on, CPython at 32K, RULER at 128K, MRCR at 64K, multilingual at 4, agent replay at 2x cache capacity with 16 agents,
and chat at 64. For an RSI loop the objective is the geometric mean of the headline cells, gated on passing L2: an
agent cannot win by giving up accuracy or by tuning one corpus.

A cell scores its steady tok/s, except RULER: its answers run from 6 to over 1,000 tokens after a long prefill, so its
steady rate follows the length of the answers. Three runs of one configuration read 27.7, 35.8 and 39.6 tok/s at 32K
(x1.43 apart), and an engine that only answers at more length would score higher. RULER scores the geometric mean of
prefill tok/s (prompt tokens over time to first token) and decode tok/s instead, both printed in rsi.json; the same three
runs are then x1.09 apart. Every cell.json carries both rates; they are free of queueing only at `closed:1`.

Cells send at least 16 requests (RULER 12, one per task; MRCR and CPython 8). With 200 prompts each, the code and chat
pools hold about 40 hidden items, where the 8 they had before held one or two. CPython at 32K is still small: 26 slices,
about 5 hidden, sent more than once.

## The engine contract

| Feature | Needed for | Hibana | Fallback when missing |
|---|---|---|---|
| Chat completions, streaming, `usage` | Everything (the only required feature) | Yes | A shim for an engine without an OpenAI API |
| Thinking toggle | Thinking on or off | `chat_template_kwargs` | Serve the default and label it |
| Per-request `seed` | Sampled runs paired by item | Yes | Pair anyway, with more noise |
| `ignore_eos` | Fixed-work cells | Yes | Skip those cells |
| Cache flush | Clean cells | `/flush_cache` | A nonce per cell |
| `cached_tokens` | Cache metrics | `prompt_tokens_details.cached_tokens` | Infer from TTFT against a cold baseline |
| `logprobs` | L0 | **No** (not on its OpenAI routes) | `infer-bench l0` says "L0 not exposed" |
| Speculation counters | tau | Server-wide `spec_stats` in `/get_server_info` (diff per cell); per request only on native `/generate` (`spec_accept_length`) | "Not exposed" (tau None in the cell) |
| Power, memory | tok/J, peak memory | Not an engine feature | A per-platform sampler (`nvidia-smi`, `tegrastats`, `powermetrics`); on a GB10 `memory.used` is N/A, so memory is the machine's (`/proc/meminfo`) plus the engine's resident set |

`infer-bench check --url URL --engine E` tests each row against a live server and prints the result and the fallback;
`run` records the cheap subset in run.json. Other engines need a registry entry (`evals/workloads/bench_v1.json`
already has `openai`, `hibana`, `sglang`, `vllm`, `llama.cpp`, `tensorfold`, `strata`) and, for tau, an adapter pinned
to the engine's version (`evals/infer_bench/speculation.py`):

| Engine | tau from | Pinned at |
|---|---|---|
| Hibana | `/get_server_info` `spec_stats`, diffed around each cell | |
| vLLM | `/metrics` `vllm:spec_decode_num_{drafts,draft_tokens,accepted_tokens}_total`, diffed; tau = 1 + accepted / drafts | v0.35.0 |
| SGLang | per request: `return_spec_tokens_details`, the final chunk's `sglext.spec_tokens_details` summed | v1.0.0 |
| llama.cpp | per request: the final chunk's `timings` (`draft_n`, `draft_n_accepted`, `predicted_n`) | v1.2.0 |

The SGLang, vLLM and llama.cpp adapters are checked against sample payloads only, not yet against live servers.
Sessions cells read server-wide counters only, so tau there is "not exposed" on SGLang and llama.cpp.

A GGUF 4-bit build and an NVFP4 build of one model are different models: cross-engine speed is only fair beside each
engine's own accuracy level.

## What sharar-eval needs

Status: **exists** (usable as is), **partial** (a piece is there, the item is not done), **missing**.

### Runner and log

| # | Change | Status | Today |
|---|---|---|---|
| R1 | `infer-bench` command, the spec and its presets | exists | `sharar-eval infer-bench run, grade, compare, gate, pressure, scorecard, rsi, check, l0, record, report, list, hidden-ids`, the spec and its hash, presets `smoke`, `speed`, `drafter`, `scheduler`, `long`, `cache`, `pressure`, `L1`, `L2`, `L3`, `standard`, `rsi` (`evals/infer_bench/`). The other speed commands still exist beside it ([open questions](#open-questions)) |
| R2 | One log format for every run (request, chunks with arrival times, usage, speculation counters), named by the spec's hash | partial | Built for `infer-bench`: `requests.jsonl` per cell (item id, prompt sha256, request fields, chunk times and sizes, reply, tool calls, usage, finish, the engine's per-request counters) and `run.json` with the spec hash; a rerun resumes. Finished runs are stored by spec hash, engine, version and model (`run --save-baseline`, `--baselines`; default `$HIBANA_RESULTS/infer-bench/baselines`). Missing: the other commands' logs |
| R3 | Steady-state window with natural stops and slot refill | exists | `infer-bench`'s closed loop and window (`evals/infer_bench/metrics.py`): from every stream decoding to the first stream draining, tokens placed on chunks by their text; also the per-request decode rate. Run on a GB10 (Flash-Next `--fast`): at 4 in flight the steady rate matched 4x the per-request rate on short prompts |
| R4 | Dispatch: `isolated`, `closed`, `sessions`, `poisson` over any corpus | exists | `infer-bench`: `closed:N` over every corpus (a flush or a tag per request isolates), `sessions:S/N` and `sessions:Fx/N` over agent corpora, `poisson:RATE[/MAX]` over the others (`openloop.py`): seeded arrivals by spec seed and cell, at most MAX in flight (default 64), the arrival-window tok/s, achieved rate, TTFT and end-to-end p50/p99 from the scheduled arrival, late arrivals. Poisson is not in the `scheduler` preset, since a rate depends on the engine. Poisson run on the mock server only |
| R5 | Sampling as an argument, recorded in every cell | partial | `cell.json` records it; the `-sampled` corpora fix their own. `infer-bench --sampling` (greedy, T,top_p,top_k or `model-card`) with a per-item seed and `--seed`; in the spec hash. `model-card` reads temperature, top_p, top_k and min_p from the checkpoint's generation_config.json (`--generation-config PATH|DIR|REPO@COMMIT`, else the checkpoint the engine reports: Hibana's and SGLang's `model_path`); the values name the sampling, and run.json records the file's sha256. Missing: `seeds=k`; the other commands keep their hard-coded presets |
| R6 | Degeneration guard on every speed cell | exists | `infer-bench` flags failed, empty and repetitive replies (zlib ratio under 0.10 on 400+ characters). With `--reference RUN` (same spec hash) a reply is also `early` (under 25% of the reference's tokens, where it ran 64 or more) or `long` (over 4x and 64 more), and a cell with tau over 1.5x the reference's is invalid; past 10% flagged a cell is invalid. `report RUN --reference BASE` reapplies the checks from the logs. Sessions cells are not compared (fixed recorded lengths) |
| R7 | Spec-hash baseline cache and `infer-bench compare` over speed, tau and quality | exists | `infer-bench compare BASE CAND`: per cell the steady and per-request speed ratios, tau of both, paired quality, pooled right/wrong and a verdict. `compare CAND` and `gate --cand CAND` find the base in the store by the candidate's spec hash (same engine and model; `--base-version` when several). Two runs of one configuration on a GB10 read speed ratios of 1.04-1.11 at 40-80 requests a cell: speed claims need repeats or larger cells |

### Corpora

| # | Change | Status | Today |
|---|---|---|---|
| C1 | Speed on RULER v2 prompts, and RULER at 256K | partial | `infer-bench --corpus ruler` times RULER v2's sets at 8k-256k and `grade` scores them from the log. 256k is a 257,024-token set, so the prompt and a 4,096-token answer fit a 262,144-token window. Run on a GB10. Missing: that set is not pinned (`sharar-eval ruler2 prepare --length 257024` makes it, over 10 minutes) |
| C2 | MRCR, graded and timed | exists | `infer-bench --corpus mrcr`: OpenAI MRCR (openai/mrcr@f4c69fa, 2/4/8 needles) sent as its own multi-turn messages at 8k-256k, about 300 items a context (prompt and answer in (C/2, C] tokens of the pinned tokenizer, needle counts in turn), output capped at 2,048. Graded from the log by MRCR's rule (0 unless the reply starts with the code, else the SequenceMatcher ratio). Run on a GB10 at 8k-256k |
| C3 | LongProc, graded and timed | partial | `infer-bench --corpus longproc`: PrincetonPLI/LongProc@44680d4's html_to_tsv, path_traversal and tom_tracking in turn at out0.5k / out2k / out8k (500 / 589 / 520 items; caps 1,024 / 4,096 / 12,288), graded from the log by a port of LongProc's evaluators (html_to_tsv matches upstream on 4,854 perturbed replies). Missing: pseudo_to_code (compiles C++), countdown (its checker evals the reply), travel_planning. Run on a GB10 |
| C4 | Long-context speed on more than one corpus | exists | `code-long` (CPython, 8k-256k, a 1,024-token walkthrough), `ruler` (8k-256k), `mrcr` (8k-256k) and `longproc` (out0.5k-out8k); the `long` preset runs all four at 8k, 32k, 128k and 256k with 1 request (RULER 256K needs its set made first, C1) |
| C5 | Speed with thinking on across corpora | exists | `infer-bench`: each corpus sets its own thinking (on for math500, capped at 16,384 tokens; off for the rest), `--thinking on|off|server` overrides it for every corpus, and cell.json records it. `bench` still sends `enable_thinking: false`; `warm-decode` defaults to thinking on |
| C6 | Multilingual speed cells (MGSM, WMT24++ prompts) | exists | `infer-bench --corpus multilingual`: MGSM and WMT24++ prompts in turn, each across its languages, for speed only; `mgsm` and `wmt` (chrF++) are the graded versions |
| C7 | SPEED-Bench throughput past 32K | partial | `infer-bench`'s `code-long`, `ruler` and `mrcr` time steady-state throughput at closed:N from 32K to 256K. SPEED-Bench's own categories still stop at 32K |
| C8 | Realistic prefill documents | exists | `infer-bench`'s long prompts are real text (CPython source, RULER haystacks, MRCR conversations) with prompt tokens and TTFT per cell. `bench`'s prefill test, with its 100-word vocabulary, is unchanged |

### Accuracy

| # | Change | Status | Today |
|---|---|---|---|
| Q1 | Levels L1-L3 as named sets with stated power | partial | `infer-bench` presets `L1` (GSM8K 300, HumanEval 164, MGSM 264, RULER 16K/64K 24 each), `L2` (all of GSM8K, HumanEval and MGSM, MBPP 500, MMLU-Pro 1,400, IFEval 541, RULER 32K/128K 120 each, MMLU-Pro 280 thinking on greedy and again sampled) and `L3` (GPQA 198 thinking off greedy and again thinking on sampled, RULER 32K/128K 120, every MRCR and LongProc item, MATH-500 500), every item once at 4 in flight: a whole corpus is `all`, the split's pool (about 80% of it under a hidden key, so no item is sent twice), and `compare` counts an item sent twice once. `list` states each level's power, the loss detected 80% of the time at d = 5% over the pool here (without a key: L1 2.3 points over 728 right/wrong items, L2 0.7 over 7,234, L3 2.1 over 896; sampled items flip more often than 5%, so read `compare`'s observed figure), `compare` at the observed d. Missing: the live agentic tasks; GPQA is gated (`HF_TOKEN`), so without it L3 is incomplete |
| Q2 | Verdict rules and escalation in sharar-eval | exists | `infer-bench gate` (`gate.py`): lossless (nothing differs and the pooled interval within 1.96 x sqrt(0.05 / n)), passed@Lk, rejected (a cell or the pooled set significantly worse, pooled below -2.0 points, or the geometric-mean speed ratio not above x1.11, `--speed-floor`) or incomplete. `--level auto` escalates L1 -> L2 -> L3 while not rejected and the pooled interval reaches below -1.0 point, and not below `--min-level` (L2 for `rsi`) unless rejected; each level keeps its run directories, compare.json and gate.json. Run live on the mock server (L1 with `--method kv-cache`, L2); not yet against a real engine |
| Q3 | L0 distribution distance over HTTP | partial | `infer-bench l0 --url BASE --cand-url CAND` (the 32 short prompts, greedy) or `l0 --runs BASE CAND` (runs made with `--logprobs K`): per domain KL(base||cand) on the base's top K, argmax agreement and where the replies diverge, compared only while the greedy replies agree. Missing: `logprobs` in Hibana (until then "L0 not exposed"), a calibrated floor, a run on real engines |
| Q4 | Required tasks by kind of method | exists | `gate --method kv-cache|sparse-attention|weight-quant|relaxed-acceptance|other` adds RULER, MRCR, LongProc / MMLU-Pro, GPQA / MATH-500, `mmlupro-think`, `mmlupro-sampled`, `gpqa-sampled` (all thinking on) to the level run; a corpus without data is skipped with a note and the verdict is incomplete, naming it |
| Q5 | Grading from a log, after the run | exists | `infer-bench grade RUN` scores GSM8K, MGSM, HumanEval, MBPP, MMLU-Pro, GPQA, IFEval, IFBench, MATH-500 and toolcall right/wrong, and RULER, WMT24++ (chrF++), MRCR and LongProc 0-100, from the logged replies with sharar-eval's scorers, no server needed. The reply only is graded: a reply capped inside its thinking scores wrong |
| Q7 | Output length of a lossy option against its baseline | exists | `length.py`, in `compare`, compare.json and the gate's verdict (`length`, `net_speed`). Thinking tokens are split from the reply by characters, since the chat API does not count them. A cell whose candidate caps more understates the growth |
| Q6 | Tool-call correctness inside a level | partial | `infer-bench --corpus toolcall`: agentperf-local's 168 turns that end in a tool call, sent with their tools; right when the reply is a well-formed call by `agent-traffic`'s check. Missing: whether it is the right call (the history is off-policy, one `bash` tool), and Claude Code's traffic |

### KV cache and multi-turn

| # | Change | Status | Today |
|---|---|---|---|
| K1 | `infer-bench record`: a recording proxy that writes replayable sessions with tool time and configuration | exists | `infer-bench record proxy` (agent-traffic's proxy, which writes serving.json: upstream, `/v1/models` and with `--engine` the engine's self-description) and `record convert`, which reads OpenAI chat and Anthropic Messages (Claude Code: text, tool_use and tool_result as chat messages and tool calls), groups requests into conversations by their first two messages and writes an agentperf-format replay with output lengths, tool time, serving configuration and models. Anthropic conversion tested on a synthetic recording only; it drops thinking and image blocks |
| K2 | Replay of recorded sessions and open SWE trajectories at scale | partial | `infer-bench --corpus agent` (agentperf-local, 8 tasks, 168 turns) or `recorded:<dir>` at `sessions:S/N` (agent_replay's steady state, recorded output lengths). Missing: open SWE trajectories converted, and longer sessions |
| K3 | Working-set sweep against cache capacity | partial | `sessions:Fx/N` sizes S as F x the KV capacity over the replay's mean open context per conversation (at least N); the capacity is `--cache-tokens`, else SGLang's `max_total_num_tokens` or Hibana's `kv_pages`, and cell.json records S, the capacity and the mean. The `cache` preset is sessions 0.5x/1x/2x/4x at 8 in flight. Missing: Hibana's mamba state slots and SSD tier in the capacity; a run on a GB10. On Flash-Next 16 open sessions (about 289K tokens open) still read 91% from cache |
| K4 | Cache report: hit rate, recompute, TTFT per turn p50 and p99 | exists | `infer-bench` sessions cells report the cached share, open context, tokens recomputed (the conversation's previous prompt, capped at this one, minus cached tokens) and TTFT p50/p99 and cached share by turn bucket (0, 1-3, 4-7, 8-15, 16-31, 32+); `report` prints them per cell |
| K5 | Correctness under pressure, paired | partial | `infer-bench pressure RUN [LOADED]` pairs each graded cell under load (closed:N > 1, poisson) item by item (an index holding another item is not a pair) with the closed:1 cell of the same corpus, with compare's verdict; given LOADED, both runs must share sampling, seed, thinking, caps, extra fields, split, hidden key and per-corpus fields. The `pressure` preset runs GSM8K 300 and all of HumanEval at 1 and 64 in flight. Missing: graded sessions (the replay has no graders) |

### Speculation, hardware, engines

| # | Change | Status | Today |
|---|---|---|---|
| E1 | tau in every cell | exists | `infer-bench` reports tau in closed, poisson and sessions cells through `--engine`'s adapter (`speculation.py`); sessions cells read server-wide counters, so SGLang and llama.cpp say "not exposed" there. `bench`, `suite` and `agent-replay` do not report tau |
| E2 | tau adapters for SGLang, vLLM, llama.cpp | partial | Hibana (`spec_stats`), vLLM v0.35.0 (`/metrics` counters), SGLang v1.0.0 (per-request `sglext`), llama.cpp v1.2.0 (per-request `timings`), in one shape: proposed, accepted, emitted, rounds. Missing: a check against live servers (tested on sample payloads) |
| E3 | Power and memory samplers | partial | `--measure power,memory` (left out of the spec hash) and `--engine-pid`: nvidia-smi, tegrastats or powermetrics every 200 ms; per cell power_w_mean, energy_j, tok_per_j, peak memory and the engine's peak RSS. On a GB10 `power.draw` is the GPU only and memory falls back to the whole machine. Missing: a run on a loaded GB10, memory on macOS, multi-GPU sums |
| E4 | More pre-flight checks: seed honoured, `logprobs`, prompt tokens against the pinned tokenizer, speculation counters, `cached_tokens` | exists | `infer-bench check --url URL --engine E`: stream usage, thinking off and on, seed honoured, `ignore_eos`, cache flush, `cached_tokens`, `logprobs`, speculation counters and prompt tokens against the pinned tokenizer, each with its fallback; `run` records the cheap subset in run.json (`contract`) |
| E5 | Engine registry | exists | `bench_v1.json` |

### Scorecard and RSI

| # | Change | Status | Today |
|---|---|---|---|
| S1 | Scorecard with headline cells and accuracy badges | exists | `--preset standard` runs the nine headline cells of `evals/workloads/headline_v2.json`; `infer-bench scorecard RUN --gate G` prints per cell steady and per-request tok/s, tau, TTFT p50 and a badge: @L1-@L3 from a gate (gate.json of `infer-bench gate`, for the run's engine version and model), not graded, INVALID or not run. Run end to end on the mock server only; the cells and their weights are still [open](#open-questions) |
| S2 | Hidden split, rotated per release | exists | Spec field `split` (public, hidden): HMAC-SHA256 of the item id with `HIBANA_INFER_BENCH_HIDDEN_KEY` (or `_KEY_FILE`) hides 20% of every corpus's pool, at least one item, the agent tasks included (toolcall's turns follow their agent task); the key's fingerprint is in the spec hash and run.json. Public leaves the hidden share out; hidden refuses without the key; a new key per release rotates it. The key holder writes the membership file (`infer-bench hidden-ids --out FILE`: every pool's hidden ids and the fingerprint), and `HIBANA_INFER_BENCH_HIDDEN_IDS=FILE` makes the improving agent's keyless public runs leave out the same items under the same spec hash; a pool the file does not list is refused. With neither, public sends every item, hidden share included, records no fingerprint and says so: not a run for an RSI agent. The pools are public, so whoever can compute the public split can infer the hidden one: the improving agent never gets the key |
| S3 | RSI objective: one JSON result, gated | exists | `--preset rsi` and `infer-bench rsi RUN --gate G [--baseline B]`: RUN/rsi.json, the weighted geometric mean of the headline cells' scores (steady tok/s; RULER prefill and decode) or of ratios to a same-spec baseline; null with reasons unless every headline cell is valid, the run is hidden and the gate passed at L2 or L3 (`gate --level auto --min-level L2`) |
| S4 | Versioned suite | exists | `bench_v1.json`, `efficiency_v1.json`, `h2h_v1.json`, `headline_v2.json`, `headline_quick_v2.json`, `short_prompts_v1.json`; a change makes a new version |

## Using what is built

```
sharar-eval infer-bench list                                                     # presets with their power, corpora
sharar-eval infer-bench check --url URL --engine hibana                          # the engine contract
sharar-eval infer-bench run --url URL --preset speed --engine hibana --engine-version V --out runs/ib/speed
sharar-eval infer-bench run --url URL --preset speed --reference runs/ib/main --out runs/ib/x   # guard against main
sharar-eval infer-bench run --url URL --preset smoke --measure power,memory --engine-pid PID --out runs/ib/p
sharar-eval infer-bench run --url URL --preset speed --sampling model-card [--generation-config REPO@COMMIT] --out runs/ib/mc
sharar-eval infer-bench run --url URL --corpus chat,gsm8k --dispatch poisson:2,poisson:8/32 --out runs/ib/open
sharar-eval infer-bench run --url URL --preset long --engine hibana --engine-version V --out runs/ib/long
sharar-eval infer-bench run --url URL --preset L1 --engine hibana --engine-version V --save-baseline --out runs/ib/l1-base
sharar-eval infer-bench grade runs/ib/l1-cand                                    # no server needed
sharar-eval infer-bench compare runs/ib/l1-base runs/ib/l1-cand                  # speed, tau, paired quality, verdict
sharar-eval infer-bench compare runs/ib/l1-cand                                  # the base from the store by spec hash
sharar-eval infer-bench gate --url BASE --candidate-url CAND --engine hibana --base-version V --cand-version V2 \
    --method kv-cache --level auto --min-level L2 --out runs/ib/gate             # lossless, passed@Lk, rejected, incomplete
sharar-eval infer-bench gate --base runs/ib/l1-base --cand runs/ib/l1-cand --level L1 --out runs/ib/gate-l1
sharar-eval infer-bench l0 --url BASE --cand-url CAND                            # needs logprobs on both
sharar-eval infer-bench run --url URL --preset pressure --out runs/ib/p && sharar-eval infer-bench pressure runs/ib/p
sharar-eval agent-traffic proxy --port 31100 --upstream URL --out rec/ [--engine hibana]   # point an agent at :31100
sharar-eval infer-bench record convert rec/ --out replay/                         # OpenAI chat or Anthropic Messages
sharar-eval infer-bench run --url URL --corpus recorded:replay/ --dispatch sessions:2x/8 [--cache-tokens N] --out runs/ib/cache
sharar-eval infer-bench report runs/ib/cache                                     # with the per-turn cache lines
sharar-eval infer-bench run --url URL --preset standard --engine hibana --engine-version V --out runs/ib/std
sharar-eval infer-bench scorecard runs/ib/std --gate runs/ib/gate
HIBANA_INFER_BENCH_HIDDEN_KEY=... sharar-eval infer-bench hidden-ids --out ids.json     # for the agent's public runs
HIBANA_INFER_BENCH_HIDDEN_IDS=ids.json sharar-eval infer-bench run --url URL --preset standard --out runs/ib/pub
HIBANA_INFER_BENCH_HIDDEN_KEY=... sharar-eval infer-bench run --url URL --preset rsi --engine-version V --out runs/ib/rsi
sharar-eval infer-bench rsi runs/ib/rsi --gate runs/ib/gate [--baseline runs/ib/rsi-main]
```

Run on a GB10 (Flash-Next, Hibana): the `smoke`, `quick`, `standard`, `L1`, `drafter`, `long` and `scheduler` presets
and MBPP, MMLU-Pro, IFEval and GPQA, with `grade` on their logs. The rest (`gate`, `l0`, `pressure`, `cache`, the hidden
split, recorded traffic, model-card sampling) has run end to end only against `evals/mock_server.py`, whose replies are
not answers: that checks the plumbing. `--preset long` needs the RULER 256K set, which `sharar-eval ruler2 prepare
--length 257024` makes; on a GB10 do that with no engine running, as the two share memory.

These runs were made with spec version `infer-bench-v0`: 8 prompts for code and chat, tags from the clock, no sampled or
thinking-on gate tasks. Version `infer-bench-v1` changes all three, so its runs do not pair with them and the quick,
standard and L2 times above marked `~` are estimates until it has run on a GB10.

Seen on a GB10 (Flash-Next `--fast`), which the design has to account for:

- tau depends on the corpus: 6.8 on the code prompts, 3.9 on chat, 9.1 on RULER at 8K, 5.1 on CPython at 128K.
- Short answers at long context mislead: RULER at 128K answers in a few tokens, so its steady rate is
  prefill (about 2 tok/s) while a request decodes at 98 tok/s; at 4 in flight, 128K prefills cut a request's decode
  to 3.5 tok/s.
- The same configuration twice gives speed ratios of 1.04-1.11 at 40-80 requests a cell, and a few graded items flip
  (batch invariance): read speed with repeats and quality only paired.
- Output caps cost accuracy: 38 of GPQA's 198 replies hit the 8,192-token cap and 2 of those were right, so its 68.2%
  is 83.1% over the replies that finished. MMLU-Pro (96 of 1,400) and MBPP (27 of 500) lose less.
- A profile's batch limit shows up as queueing: chat at 16 in flight on `--fast` is no faster than at 4 (229 against
  223 tok/s) and waits 13 s for a first token. `--throughput` admits it: chat runs at 530 tok/s at 16
  and 903 at 64, while code with a single request drops from 161 to 141.

## Order of work

1. **Speed preset** (R1-R6, C1, C4, C5, E1 for Hibana): the runner, the log, the steady-state window, the guard,
   tau, and corpora to 256K including RULER prompts. *Built; run on a GB10. Poisson, model-card sampling and the
   reference guard built since, on the mock server only.*
2. **Grading from the log and the levels** (Q1, Q2, Q4, Q5): L1-L3 with power and verdicts. *Built: L1-L3, grade
   for every graded corpus, compare, gate with escalation and required tasks, the baseline store. Remains: live
   agentic tasks in L3, a gate run on a GB10.*
3. **Record and cache preset** (K1-K5). *Built, Anthropic traffic and capacity-relative sessions included. Remains:
   graded sessions for K5, open SWE trajectories (K2), a sweep on a GB10.*
4. **Long-context corpora** (C2, C3) and L3. *MRCR and three of LongProc's six tasks built, and run on a GB10 with
   RULER to 256K.*
5. **Scorecard and RSI** (S1-S3), then **other engines** (E2-E4) and **power** (E3). *Built; the adapters unchecked
   against live SGLang, vLLM and llama.cpp; `logprobs` missing in Hibana for L0.*

## Open questions

- Which open SWE trajectory sets, and are their licenses usable?
- Whether the RSI objective should carry an error bar: today it is one number, and two runs of one configuration differ.
- The headline cells: which 8-10, and their weights in the RSI objective (headline_v2 is a first pick, weight 1 each).
- Who holds the hidden key and runs the hidden split (the split itself is keyed and rotates with the key).
- Whether L0 waits for `logprobs` in Hibana or uses native `/generate` first.
- Whether the existing speed commands are retired once `infer-bench` covers them, or kept as versioned protocols.
