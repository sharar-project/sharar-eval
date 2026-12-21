"""infer-bench: one runner for speed, accuracy and cache behaviour on the same requests (docs/infer-bench.md).

    sharar-eval infer-bench list                                              # presets and corpora
    sharar-eval infer-bench run --url URL --preset smoke --out runs/ib/x      # a few minutes
    sharar-eval infer-bench run --url URL --preset speed --engine hibana --engine-version V --out runs/ib/x
    sharar-eval infer-bench report runs/ib/x [runs/ib/base]                   # with a second run: ratios to it
    sharar-eval infer-bench scorecard runs/ib/std --gate GATE                 # the headline cells, badged
    sharar-eval infer-bench rsi runs/ib/rsi --gate GATE                       # one JSON: the gated objective

Modules: spec (presets, the spec and its hash), corpora (the prompts), client (one streamed request), metrics (the
steady-state window, the degeneration guard, speculation), run (cells, the log, the command), hidden (the keyed
held-out split), scorecard (headline cells, badges, the RSI objective), anthropic (Messages traffic as OpenAI chat).
"""
