# infer-bench: speed on recorded multi-turn sessions

`sharar-eval infer-bench` measures how fast an engine serves real multi-turn work: sessions the benchmarked model wrote
itself, replayed with their context, their cache reuse and their pauses. The result is a Pareto frontier, total tokens per
second against the speed each agent gets, and one number for how far it sits ahead of a reference.

It measures speed only. A change that can alter the answers has to pass an accuracy suite too (`sharar-eval run`).

## Quick start

```sh
# 1. once per model: record sessions with it (24: one of each length and kind)
uv run sharar-eval infer-bench gather --url $URL --out runs/ib/set --each 3 --python /path/to/python3.10
# 2. a run, and another one of the change to judge
uv run sharar-eval infer-bench run rsi --set runs/ib/set --url $URL --engine hibana --engine-version "main@abc1234 fast" \
    --engine-pid $PID --out runs/ib/ref
# 3. the change against the reference
uv run sharar-eval infer-bench report runs/ib/new --reference runs/ib/ref --json new.json
```

## The three configurations

| `run ...` | For | Loads | Time on a GB10 (Qwen4-35B-A3B) |
|---|---|---|---|
| `fixed --batch 1,4 --context 8k` | Fast iteration on one batch size and context length | Each batch size at each context: one turn from each of up to 16 sessions, no pauses | 11 to 13 minutes with 6 sessions at 4K; a set with 16 for the context takes longer |
| `rsi` | Every step of an automatic optimization loop | The realistic frontier at 4 and 16 agents, pauses capped at 60 s | 35 minutes |
| `full` | Reports | The realistic frontier at 4, 16, 64 and 128 agents, pauses capped at 300 s, and nine diagnostic frontiers at 1, 4 and 16 | overnight: about 9 hours (estimate, not run yet) |

- **Realistic.** Each agent works through whole sessions in order, joining the first one 25-75% of the way in, so later turns
  find the conversation in the cache. All kinds and lengths run together. After a turn the agent is silent for as long as its
  tool ran, or for a person's pause drawn from [TraceLab](https://arxiv.org/abs/2606.30560)'s measurements (median 1.4
  minutes, a tenth over 20.6), the same in every run. The number of scored turns is fixed, and an agent that is done keeps
  working until the last one is.
- **Fixed.** N requests in flight on turns whose prompt is within 25% of the context asked for. The conversation before the turn is in the
  cache, and what the turn adds is not. The same turns are scored at every batch size.
- **Diagnostic.** The same as fixed, on two turns of each of up to 16 sessions of one kind (new, mixed, copied) and one band of
  lengths (1K-8K, 16K-32K, 64K-128K). They say where a gain comes from: one that shows only on `copied` comes from copying.

A run resumes where it stopped. A set must have as many sessions for a load as the load has agents; the command says so before it
starts.

## The sessions

`gather --each N` records 8 x N sessions that end at 1K, 2K, 4K ... 128K tokens (`--each 50` is 400). Up to 8K they are chats with a
coding assistant, from 32K on Claude Code at work in a real repository, and 16K is half of each. The same model plays the user: it
sees the replies and writes the next request. Every session starts from a real issue of a repository of its own.

A session's kind is the work its user asks for, in equal parts: **new** (designs, explanations, new modules), **mixed** (issues and
follow-ups) or **copied** (files rewritten, moved and renamed with their text kept). The share of a reply that an n-gram lookup would
have guessed from the context is shown beside it and never accepts, drops or relabels a session. `reply` is that share outside the
thinking, and `from before` leaves out what the thinking of the same turn holds: a model that drafts its answer there and then writes it
out copies itself, even in new work. Drafters gain from that, so the runs keep it, and a gain on `new` can come from it.

A session that stops under 70% of its length is recorded again, and so is a `new` or `copied` one in which nothing asked for was done
yet; a `mixed` one may stop within a fix. Each has three tries, and the table that `gather` prints says why tries failed. Thinking
does not count towards a chat's length, because chats do not send it back, but it is part of the replies that are replayed and timed.

- **Several machines:** the plan depends on N alone. Give each job `--shard I/M` and one shared `--out`, then run once with `--write`. A
  job started again goes on with what is missing. `--first 24` records one session of each length and kind.
- **The agent runs in a sandbox** (Landlock on Linux 6.12 or later, else bubblewrap): it writes to its own directory only and reaches
  only the recording proxy. `gather` tests the sandbox first and refuses to start when anything gets through. `--prepare` fetches and
  installs the repositories and needs the network; the sessions do not.
- **A model that cannot turn its thinking off** plays the user with `--user-effort low`.
- **The set** is `sessions.jsonl` and a `manifest.json` that pins it by hash, with a table of what each length and kind holds.

## The numbers

- **tok/s:** the output rate over all agents, pauses included.
- **slow agents:** the speed the slowest tenth of the agents get over their whole turns, from the request to the last token, thinking
  included. The time to the first token is shown and decides nothing.
- **speedup and score:** at each load, the reference's seconds for the same turns over the run's, then the geometric mean over the
  loads (the realistic ones, where a run has them). Several run directories of one spec are several settings of one engine, and the best counts at each load.
- **By part:** the speedup on each kind and band of lengths within the realistic loads, with its interval. The order of two engines
  depends on the mix only when one part is clearly ahead and another clearly behind.
- **Memory is a cap:** an engine may hold 110 GiB in total (`--memory-cap`) and trade it for speed as it likes. A point over the cap does not count.
  It is read from the NVIDIA driver on the machine that runs the command, so the client has to run beside the engine; without it there is a speedup and no score.

Ways to look faster that do not work:

| Way | Why it fails |
|---|---|
| Write longer or shorter replies | Each turn is charged for its recorded length at the pace the engine wrote; `reply` shows how long the replies ran |
| Hold back the first token to look faster afterwards | The whole turn is timed |
| Serve the easy agents and starve one | Every agent's fixed turns must finish, and all count |
| Report tokens that were not sent | The client counts the text it received |
| Loop on one phrase, which speculation drafts easily | A load with more than 10% such replies is invalid |

## Limits

- **Noise.** Measured on Qwen4-35B-A3B `--exact` with 12 chats of 1K to 16K, the same server and setup twice: `rsi` read 1.009x [0.977, 1.042], and `fixed` at 4K with 6 sessions 0.980x
  [0.950, 1.010], one of its two loads 6% off. Treat a difference under about 3% on `rsi`, and more on `fixed` with few sessions, as nothing. The interval covers which sessions were drawn, not what differs between two launches of a server.
- **The loads and times of `rsi` and `full` are provisional.** They were tried with 12 chats of 1K to 16K; the 400-session set they are meant for has not
  been recorded yet. The recorder has been run on Claude Code sessions of 16K and 32K, not yet of 64K and 128K.
- **Sessions belong to the model that wrote them.** Compare engines and settings on one model's set, not two models.
