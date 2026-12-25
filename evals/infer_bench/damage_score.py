"""How likely an unmodified engine finds each token of a list of replies: the half of `infer-bench damage` that needs the
model. damage.py runs this file by path with the Python of a Hibana checkout, one model load, nothing served.

    HIBANA/.venv/bin/python damage_score.py JOBS.json OUT.json      # HIBANA_* set by damage.py: the exact profile

Each job is a conversation and the reply another engine gave it. The reply is encoded again from its text, so no token ID
or probability the other engine reports is trusted, and prefilled behind its prompt; row t of the logits then says what
this engine would have written next. Per reply token:

- greedy: the regret, log p(this engine's first choice) - log p(token), 0 where the two agree;
- sampled: with q the law the request asked for (temperature, top_k, top_p, renormalized), the surprise -log q(token) less
  its expectation, the entropy of q. Its mean is 0 for a reply drawn from q, whatever the text. A token q cannot give is
  `outside` and has no surprise.

A reply that ended by itself is scored for its end too, so one cut short costs what stopping there was worth.
"""
from __future__ import annotations

import json
import sys
import time

CHUNK = 512  # rows a forward: far above the 64 where Hibana's lossy decode paths start


def reply_ids(tok, job: dict, chat_format: str) -> list[int]:
    """The reply as the model wrote it, put back from the parts the API split it into."""
    think, text = job["reasoning"], job["text"]
    if chat_format == "muse":  # a message to itself, then one to the user
        said = [f" to={to}<|message|>{x}" for to, x in (("self", think), ("user", text)) if x]
        return tok.encode("<|eom|><|start|>assistant".join(said))
    return tok.encode(think + ("</think>" if think and text else "") + text)


def greedy_rows(logp, tokens, stops):
    """Regret per row; the token -1 stands for the end of the reply, by any of the stop tokens."""
    return logp.max(-1).values - picked(logp, tokens, stops)


def picked(logp, tokens, stops):
    own = logp.gather(1, tokens.clamp(min=0)[:, None])[:, 0]
    return own.where(tokens >= 0, logp[:, stops].max(-1).values)


def sampled_rows(logp, tokens, stops, temperature: float, top_k: int, top_p: float):
    """(surprise - entropy, outside) per row under the request's own sampling law."""
    import torch
    x = torch.log_softmax(logp / temperature, -1)
    top = x.topk(top_k if top_k > 0 else x.shape[-1], -1)
    p = top.values.exp() / top.values.exp().sum(-1, keepdim=True)
    keep = p.cumsum(-1) - p < top_p
    logq = torch.log(p * keep / (p * keep).sum(-1, keepdim=True))
    entropy = -(logq.exp() * logq.where(keep, 0.0)).sum(-1)
    match = (top.indices == tokens[:, None]) | ((tokens < 0)[:, None] & torch.isin(top.indices, stops))
    hit = (match & keep)
    own = logq.where(hit, -torch.inf).max(-1).values
    outside = ~hit.any(-1)
    return (-own - entropy).where(~outside, 0.0), outside


def score(ex, model, tok, template, served, job: dict, chunks) -> dict:
    import torch
    prompt = tok.encode(template.render(job["messages"], enable_thinking=job["thinking"]))
    if job["prompt_tokens"] is not None and len(prompt) != job["prompt_tokens"]:
        return {"error": f"the prompt is {len(prompt)} tokens here and was {job['prompt_tokens']} there"}
    reply = reply_ids(tok, job, served.chat_format)
    ids = prompt + reply
    targets = torch.tensor(ids[1:] + ([-1] if job["finish"] == "stop" else []), device="cuda")
    lo, stop, s, out = len(prompt) - 1, torch.tensor(served.stop_token_ids, device="cuda"), job["sampling"], []
    for row, logp in chunks(ex, model, ids, CHUNK, len(prompt)):
        a, b = max(lo, row), min(row + logp.shape[0], len(targets))
        if a >= b:
            continue
        part, want = logp[a - row:b - row], targets[a:b]
        if s.get("temperature"):
            out.append(torch.stack([x.float() for x in sampled_rows(part, want, stop, s["temperature"], s.get("top_k", -1), s.get("top_p", 1.0))], 1))
        else:
            out.append(greedy_rows(part, want, stop)[:, None])
    rows = torch.cat(out).cpu()
    if len(rows) != len(targets) - lo:
        return {"error": f"{len(rows)} rows for {len(targets) - lo} tokens"}
    return {"tokens": len(rows), "values": [round(x, 4) for x in rows[:, 0].tolist()],
            **({"outside": int(rows[:, 1].sum())} if s.get("temperature") else {})}


def main(jobs_path: str, out_path: str) -> int:
    from gate.lossy_gate import logprob_chunks
    from hibana import target as targets
    from hibana.engine import config
    from hibana.engine.executor import Executor

    jobs = json.loads(open(jobs_path).read())
    started = time.perf_counter()
    cfg = config.EngineConfig.from_env()
    config.install(cfg)
    served = targets.get(cfg.target)
    snap = served.snapshot_dir()
    model = targets.load_model(served, snap, log=print)
    longest = max((j["prompt_tokens"] or 0) + (j["completion_tokens"] or 0) for j in jobs) + 1024
    ex = Executor(model, log=print, max_batch=1, max_context=max(16384, longest))
    tok, template = served.tokenizer(snap), served.chat_template(snap)
    loaded = time.perf_counter()
    print(f"loaded in {loaded - started:.0f} s", flush=True)
    rows = [score(ex, model, tok, template, served, j, logprob_chunks) for j in jobs]
    with open(out_path, "w") as f:
        json.dump({"model": f"{served.model_id}@{served.model_revision}", "config": cfg.describe(), "chunk": CHUNK,
                   "load_s": round(loaded - started, 1), "score_s": round(time.perf_counter() - loaded, 1), "rows": rows}, f)
    print(f"scored {len(rows)} replies in {time.perf_counter() - loaded:.0f} s", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main(*sys.argv[1:]))
