"""infer-bench: one runner for speed, accuracy and cache behaviour on the same requests (docs/infer-bench.md).

    sharar-eval infer-bench list                                              # presets and corpora
    sharar-eval infer-bench run --url URL --preset smoke --out runs/ib/x      # a few minutes
    sharar-eval infer-bench run --url URL --preset speed --engine hibana --engine-version V --out runs/ib/x
    sharar-eval infer-bench report runs/ib/x [runs/ib/base]                   # with a second run: ratios to it
    sharar-eval infer-bench scorecard runs/ib/std --gate GATE                 # the headline cells, badged
    sharar-eval infer-bench rsi runs/ib/rsi --gate GATE                       # one JSON: the gated objective
    sharar-eval infer-bench report runs/ib/x --reference runs/ib/main         # the guard's reference checks
    sharar-eval infer-bench pressure runs/ib/p [runs/ib/loaded]               # graded cells under load vs closed:1
    sharar-eval infer-bench check --url URL --engine vllm                     # the engine contract: feature, result, fallback
    sharar-eval infer-bench l0 --url BASE --cand-url CAND                     # L0: KL and argmax agreement per domain
    sharar-eval infer-bench gate --url URL --candidate-url URL2 --base-version V --method kv-cache --out runs/ib/g
    sharar-eval infer-bench hidden-ids --out ids.json                         # with the key: the public split's membership

Modules: spec (presets, the spec and its hash), corpora (the prompts), graded (the graded corpora of sharar-eval
accuracy, hard and tts, multilingual and toolcall), longctx (MRCR and LongProc: items and graders), client (one
streamed request), metrics (the steady-state window, the degeneration guard), speculation (tau per engine), power
(power and memory sampling), check (the engine contract), l0 (distribution distance from top_logprobs), run (cells,
the log, the command), openloop (poisson dispatch), sessions (multi-turn dispatch, cache sizing and report,
recording), modelcard (model-card sampling), reference (the guard against a reference run), grade (grading from the
log, compare, power), gate (levels, required tasks, escalation and the verdict), baselines (runs stored by spec hash),
pressure (quality under load, paired), hidden (the keyed held-out split and its membership file), scorecard (headline cells, badges, the RSI
objective), anthropic (Messages traffic as OpenAI chat).
"""
