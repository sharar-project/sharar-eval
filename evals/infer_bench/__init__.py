"""infer-bench: how fast an engine serves recorded multi-turn sessions, as a Pareto frontier (docs/infer-bench.md).

    sharar-eval infer-bench gather --url URL --each 3 --out SET --python PY310    # record sessions with the model
    sharar-eval infer-bench run rsi --set SET --url URL --out runs/ib/x           # or fixed, or full
    sharar-eval infer-bench report runs/ib/x --reference runs/ib/ref

Modules: spec (the three configurations), replay (sends a load and summarizes it), report (the frontier against a
reference), client (one streamed request), speculation (accepted length per engine), memory (what the engine holds).
The recording: gather (an agent's session, the set), lengths (the plan of a set, the chats), sandbox and jail (where
the agent runs), anthropic (its traffic as chat messages), copying (how much of a reply repeats its context).
"""
