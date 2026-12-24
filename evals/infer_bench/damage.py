"""The quick damage check: a trusted exact engine reads what a lossy one wrote and says how far it strays, in minutes.

    sharar-eval infer-bench run --url URL --preset damage --engine hibana --out runs/ib/d   # the lossy engine writes
    sharar-eval infer-bench damage runs/ib/d --hibana ~/hibana-trusted                      # its server stopped

It can reject a method and never approves one: text that `exact` finds likely can still be a wrong answer. `score` decides.

The exact engine is loaded from the checkout given with --hibana, which must have no uncommitted change, so an agent that
edits the lossy engine does not edit its judge. Only the replies' text is taken from the run (damage_score.py encodes it
again): token IDs, probabilities or an agreement the lossy engine reports about itself are not read. Per cell:

- greedy cells: top-1 agreement, the share of reply tokens that are `exact`'s own first choice given the same text before
  them, and the regret, how many nats less likely than that choice they are on average. Agreement counts a near tie as much
  as a wrong turn, regret weighs them; a token of equal probability agrees.
- sampled cells: the surprise less the entropy `exact` expects at that point, 0 on average for a faithful sampler, above
  for a noisier one, below for one that plays safe; and the share of tokens `exact` could not have sampled at all.

A run is rejected when the regret of a greedy cell is above LIMIT with its whole interval. The sampled measures are shown and
decide nothing: they tell `fast` from `exact`, and not a harmful acceptance rule from a mild one.

The intervals are over replies, since the tokens of one reply are not independent.
"""
from __future__ import annotations

import json
import math
import os
import subprocess
from pathlib import Path

from evals.infer_bench import corpora, grade
from evals.infer_bench import spec as specs

VERSION = "infer-bench-damage-v1"
# Nats per token. Flash-Next, regret on MGSM and code, then points lost on 400 and 100 of their questions:
#   exact 0.01, 0.00; fast (accept 3:2) 0.10, 0.04: +0.8, -6; accept 4:4 0.20, 0.09: -2.5, -9; accept 8:8 0.31, 0.23: -33, -28
LIMIT = 0.15


def jobs(run: Path, limit: int | None = None) -> list[dict]:
    """The run's replies with the conversations that led to them, made again from the spec and checked by their hash.
    Cells with tools are left out: a parsed call is not the text the engine wrote."""
    from evals.infer_bench.run import body, prompt_sha256
    meta = json.loads((run / "run.json").read_text())
    spec, out = specs.Spec(**{**meta["spec"], "cells": tuple(meta["spec"]["cells"])}), []
    for cell in sorted((run / "cells").iterdir()):
        about, log = json.loads((cell / "cell.json").read_text()), sorted(grade.log(cell), key=lambda r: r["index"])
        corpus, thinking = about["corpus"], about["thinking"]
        items = corpora.items(corpus, about["context"], len(log), f"{meta['tag']}-{cell.name}", spec.split)
        if any(it.get("tools") for it in items):
            continue
        for it, r in list(zip(items, log))[:limit]:
            b = body(specs.for_corpus(spec, corpus), meta["model"], it, thinking)
            if it["id"] != r["item"] or prompt_sha256(it, b) != r["prompt_sha256"]:
                raise SystemExit(f"infer-bench: {cell.name} {r['item']}: the prompt cannot be made again (other datasets, "
                                 "another hidden key or another version of the suite)")
            if r.get("error"):
                raise SystemExit(f"infer-bench: {cell.name} {r['item']} failed: {r['error']}")
            usage = r.get("usage") or {}
            out.append({"cell": cell.name, "item": r["item"], "messages": b["messages"], "thinking": thinking == "on",
                        "reasoning": r.get("reasoning") or "", "text": r.get("text") or "", "finish": r.get("finish"),
                        "sampling": {k: b[k] for k in ("temperature", "top_p", "top_k") if k in b},
                        "prompt_tokens": usage.get("prompt_tokens"), "completion_tokens": usage.get("completion_tokens")})
    return out


def mean(totals: list[float], counts: list[int]) -> dict:
    """The per-token mean over replies, with the 95% interval of a ratio of two means."""
    n, tokens = len(counts), sum(counts)
    m = sum(totals) / tokens
    var = sum((t - m * c) ** 2 for t, c in zip(totals, counts)) * n / max(1, n - 1) / tokens ** 2
    half = 1.96 * math.sqrt(var)
    return {"mean": m, "ci95": [m - half, m + half]}


def cell(rows: list[dict], sampled: bool) -> dict:
    counts = [r["tokens"] for r in rows]
    values = mean([sum(r["values"]) for r in rows], counts)
    out = {"replies": len(rows), "tokens": sum(counts)}
    if sampled:
        return {**out, "surprise": values, "outside": mean([r["outside"] for r in rows], counts)}
    return {**out, "agreement": mean([sum(v <= 0 for v in r["values"]) for r in rows], counts), "regret": values}


def summarize(work: list[dict], rows: list[dict]) -> dict:
    if len(work) != len(rows):
        raise SystemExit(f"infer-bench: {len(rows)} replies scored of {len(work)}")
    if bad := [f"{j['cell']} {j['item']}: {r['error']}" for j, r in zip(work, rows) if "error" in r]:
        raise SystemExit("infer-bench: not scored: " + "; ".join(bad[:5]))
    return {name: cell([r for j, r in zip(work, rows) if j["cell"] == name],
                       next(bool(j["sampling"].get("temperature")) for j in work if j["cell"] == name))
            for name in dict.fromkeys(j["cell"] for j in work)}


def judge(cells: dict) -> tuple[str, list[str]]:
    bad = [f"{name}: regret {c['regret']['mean']:.3f} nats, at least {c['regret']['ci95'][0]:.3f}, over the limit of {LIMIT}"
           for name, c in cells.items() if "regret" in c and c["regret"]["ci95"][0] > LIMIT]
    return ("rejected", bad) if bad else ("not rejected", ["this is not a pass: `score` decides"])


def git(checkout: Path, *args: str) -> str:
    return subprocess.run(["git", "-C", str(checkout), *args], capture_output=True, text=True, check=True).stdout.strip()


def trusted(checkout: Path, target: str) -> tuple[list[str], dict, str]:
    """The scorer's command on a clean Hibana checkout, its environment (the target's exact profile, as the checkout's own
    lossy gate resolves it) and the commit."""
    if dirty := git(checkout, "status", "--porcelain"):
        raise SystemExit(f"infer-bench: {checkout} has uncommitted changes, so it cannot judge:\n{dirty}")
    python = checkout / ".venv" / "bin" / "python"
    plan = ("import json, lossy_gate as g; p = g.arm_plan(g.resolve({t!r}, 'exact', {{}})); "
            "print(json.dumps(p['env']))").format(t=target)
    path = f"{checkout / 'tools'}:{checkout}"
    env = {**{k: v for k, v in os.environ.items() if not k.startswith("HIBANA_")}, "PYTHONPATH": path,
           "PATH": f"{python.parent}:/usr/local/cuda/bin:{os.environ['PATH']}", "CUDA_HOME": "/usr/local/cuda",
           "PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True",
           "PYTHONDONTWRITEBYTECODE": "1", "TOKENIZERS_PARALLELISM": "false", "HF_HUB_OFFLINE": "1"}
    got = subprocess.run([python, "-c", plan], capture_output=True, text=True, env=env)
    if got.returncode:
        raise SystemExit(f"infer-bench: {checkout} does not resolve {target} exact:\n{got.stderr[-2000:]}")
    env.update(json.loads(got.stdout.splitlines()[-1]))
    # -P: the scorer's own folder has a gate.py, which would hide the checkout's tools/gate
    return [str(python), "-P", str(Path(__file__).with_name("damage_score.py"))], env, git(checkout, "rev-parse", "HEAD")


def busy() -> str:
    return subprocess.run(["nvidia-smi", "--query-compute-apps=pid,process_name", "--format=csv,noheader"],
                          capture_output=True, text=True).stdout.strip()


def render(d: dict) -> str:
    def pct(x):
        return f"{100 * x['mean']:.2f}% [{100 * x['ci95'][0]:.2f}, {100 * x['ci95'][1]:.2f}]"

    def nats(x):
        return f"{x['mean']:+.4f} [{x['ci95'][0]:+.4f}, {x['ci95'][1]:+.4f}] nats"
    lines = [f"{d['run']} read by exact at {d['judge'][:12]}"]
    for name, c in d["cells"].items():
        lines.append(f"  {name:<32} {c['replies']:>4} replies {c['tokens']:>7} tokens  "
                     + (f"top-1 agreement {pct(c['agreement'])}  regret {nats(c['regret'])}" if "regret" in c else
                        f"surprise {nats(c['surprise'])}  outside {pct(c['outside'])}"))
    return "\n".join([*lines, f"{d['verdict']}: " + "; ".join(d["reasons"])])


def damage_cmd(args) -> int:
    run, checkout = Path(args.run), Path(args.hibana).expanduser().resolve()
    work = jobs(run, args.limit)
    command, env, commit = trusted(checkout, args.target)
    if other := busy():
        raise SystemExit(f"infer-bench: the GPU is in use, so the exact engine is not loaded:\n{other}")
    asked, answered = run / "damage-jobs.json", run / "damage-rows.json"
    asked.write_text(json.dumps(work))
    subprocess.run([*command, str(asked.resolve()), str(answered.resolve())], env=env, cwd=checkout, check=True)
    got = json.loads(answered.read_text())
    cells = summarize(work, got["rows"])
    verdict, reasons = judge(cells)
    d = {"version": VERSION, "verdict": verdict, "reasons": reasons, "limit": LIMIT, "run": str(run), "judge": commit, **{k: got[k] for k in ("model", "config", "chunk", "load_s", "score_s")},
         "cells": cells}
    (run / "damage.json").write_text(json.dumps(d, indent=1) + "\n")
    print(render(d))
    return 0


def add_parser(sub) -> None:
    p = sub.add_parser("damage", help="how far a run's replies stray from what a trusted exact engine would write")
    p.add_argument("run")
    p.add_argument("--hibana", required=True, help="a clean Hibana checkout with its .venv: the trusted exact engine")
    p.add_argument("--target", default="flashnext", help="the Hibana target that serves the run's model")
    p.add_argument("--limit", type=int, help="read only the first N replies of each cell")
    p.set_defaults(fn=damage_cmd)
