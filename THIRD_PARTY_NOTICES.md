# Third-party notices

sharar-eval vendors two instruction-following checkers and ports two long-context graders. Each vendored file keeps its original copyright header; a port names its origin in its docstring.

| Origin | What sharar-eval takes from it | License |
|---|---|---|
| Google Research IFEval, <https://github.com/google-research/google-research/tree/master/instruction_following_eval> | The IFEval instruction checkers in `evals/ifeval/` | Apache License 2.0, Copyright The Google Research Authors |
| AllenAI IFBench, <https://github.com/allenai/IFBench>, snapshot `1c40f0c` | IFBench's out-of-distribution instruction checkers in `evals/ifbench/` (changes listed in `instructions_registry.py`) | Apache License 2.0, Copyright 2025 Allen Institute for AI |
| Princeton PLI LongProc, <https://github.com/princeton-pli/LongProc>, snapshot `673ec4c` | The html_to_tsv, path_traversal and tom_tracking evaluators of `longproc/`, ported to `evals/infer_bench/longctx.py` (html_to_tsv's table comparison without pandas) | Apache License 2.0, Copyright the LongProc authors (Princeton PLI) |
| Databricks Dolly 15k, <https://huggingface.co/datasets/databricks/databricks-dolly-15k>, revision `bdd27f4` | The 200 chat prompts of `evals/workloads/short_prompts_v1.json`, unchanged but for surrounding whitespace | CC BY-SA 3.0, Copyright Databricks, Inc. |
| BigCodeBench, <https://huggingface.co/datasets/bigcode/bigcodebench>, revision `b74c0d0` | 100 of the same file's code prompts, with a closing sentence added | Apache License 2.0, Copyright the BigCode authors |
| HumanEvalPack, <https://huggingface.co/datasets/bigcode/humanevalpack>, revision `9a41762` | The other 100 code prompts (C++, Go, Java, JavaScript, Rust), with a closing sentence added | MIT License, Copyright the BigCode authors |
| OpenAI MRCR, <https://huggingface.co/datasets/openai/mrcr>, revision `f4c69fa` | The grading rule of the dataset card, in `evals/infer_bench/longctx.py` | MIT License, Copyright OpenAI |
