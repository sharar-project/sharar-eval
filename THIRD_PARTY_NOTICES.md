# Third-party notices

sharar-eval vendors two instruction-following checkers and a list of issues. Each vendored source file keeps its original copyright header.

| Origin | What sharar-eval takes from it | License |
|---|---|---|
| Google Research IFEval, <https://github.com/google-research/google-research/tree/master/instruction_following_eval> | The IFEval instruction checkers in `evals/ifeval/` | Apache License 2.0, Copyright The Google Research Authors |
| AllenAI IFBench, <https://github.com/allenai/IFBench>, snapshot `1c40f0c` | IFBench's out-of-distribution instruction checkers in `evals/ifbench/` (changes listed in `instructions_registry.py`) | Apache License 2.0, Copyright 2025 Allen Institute for AI |
| Nebius SWE-rebench-V2, <https://huggingface.co/datasets/nebius/SWE-rebench-V2>, revision `d7608f0` | Issue texts, repositories and commits in `evals/infer_bench/projects.json` and `more_projects.json` | CC BY 4.0, Copyright Nebius |
