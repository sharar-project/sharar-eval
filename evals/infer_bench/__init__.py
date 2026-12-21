"""infer-bench: one runner for speed, accuracy and cache behaviour on the same requests (docs/infer-bench.md).

    sharar-eval infer-bench list                                              # presets and corpora
    sharar-eval infer-bench run --url URL --preset smoke --out runs/ib/x      # a few minutes
    sharar-eval infer-bench run --url URL --preset speed --engine hibana --engine-version V --out runs/ib/x
    sharar-eval infer-bench report runs/ib/x [runs/ib/base]                   # with a second run: ratios to it
    sharar-eval infer-bench check --url URL --engine vllm                     # the engine contract: feature, result, fallback
    sharar-eval infer-bench l0 --url BASE --cand-url CAND                     # L0: KL and argmax agreement per domain

Modules: spec (presets, the spec and its hash), corpora (the prompts), client (one streamed request), metrics (the
steady-state window, the degeneration guard), speculation (tau per engine), power (power and memory sampling), check
(the engine contract), l0 (distribution distance from top_logprobs), run (cells, the log, the command).
"""
