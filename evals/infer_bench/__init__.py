"""infer-bench: one runner for speed, accuracy and cache behaviour on the same requests (docs/infer-bench.md).

    sharar-eval infer-bench list                                              # presets and corpora
    sharar-eval infer-bench run --url URL --preset smoke --out runs/ib/x      # a few minutes
    sharar-eval infer-bench run --url URL --preset speed --engine hibana --engine-version V --out runs/ib/x
    sharar-eval infer-bench report runs/ib/x [runs/ib/base]                   # with a second run: ratios to it
    sharar-eval infer-bench report runs/ib/x --reference runs/ib/main         # the guard's reference checks
    sharar-eval infer-bench pressure runs/ib/p [runs/ib/loaded]               # graded cells under load vs closed:1

Modules: spec (presets, the spec and its hash), corpora (the prompts), client (one streamed request), metrics (the
steady-state window, the degeneration guard, speculation), run (cells, the log, the command), openloop (poisson
dispatch), sessions (multi-turn dispatch, cache sizing and report, recording), modelcard (model-card sampling),
reference (the guard against a reference run), grade (grading and compare), pressure (quality under load, paired).
"""
