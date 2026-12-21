"""`--sampling model-card`: the checkpoint's own sampling, from its generation_config.json.

Where the config comes from, in order: `--generation-config PATH` (the file, or a checkpoint directory holding it);
`--generation-config REPO@REV`, a Hugging Face repo at a commit hash, fetched once under the datasets directory; else
what the engine reports: Hibana's (and SGLang's) /get_server_info name the checkpoint (`model_path`, and Hibana's
`revision`), read from disk where the path is local, fetched as REPO@REV where the revision is a commit hash. An engine
that reports neither stops the run with what to pass.

The values (temperature, top_p, top_k, min_p, where the config has them) become the sampling name
"model-card:min_p=0.0,temperature=0.6,top_k=20,top_p=0.95", so they are in the spec's hash: model-card runs of two
checkpoints whose configs differ never share a hash. run.json records the source and the file's sha256.
"""
from __future__ import annotations

import hashlib
import json
import re
from pathlib import Path

from evals.infer_bench import spec as specs

FILE = "generation_config.json"
COMMIT = re.compile(r"[0-9a-f]{40}")


def fetch(repo: str, rev: str) -> Path:
    """REPO's generation config at commit REV, downloaded once."""
    from evals import datasets
    if not COMMIT.fullmatch(rev):
        raise SystemExit(f"infer-bench: {repo}@{rev}: give the revision as a 40-character commit hash, so the config is pinned")
    path = datasets.ROOT / "generation-config" / repo / rev / FILE
    if not path.is_file():
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(datasets.download(f"https://huggingface.co/{repo}/resolve/{rev}/{FILE}"))
    return path


def locate(source: str | None, info: dict | None) -> Path:
    if source:
        path = Path(source).expanduser()
        if path.is_dir():
            path = path / FILE
        if path.is_file():
            return path
        if "@" in source and not path.exists():
            repo, rev = source.rsplit("@", 1)
            return fetch(repo, rev)
        raise SystemExit(f"infer-bench: --generation-config {source}: no such file, directory or REPO@REV")
    info = info if isinstance(info, dict) else {}
    model, rev = info.get("model_path") or "", info.get("revision") or ""
    if model and (Path(model).expanduser() / FILE).is_file():
        return Path(model).expanduser() / FILE
    if model.count("/") == 1 and not model.startswith(("/", ".", "~")) and COMMIT.fullmatch(rev):
        return fetch(model, rev)
    raise SystemExit("infer-bench: --sampling model-card: the engine does not report its checkpoint's generation config; "
                     "give --generation-config PATH or REPO@COMMIT")


def values(config: dict) -> dict:
    """The sampling fields infer-bench sends, from a generation config."""
    out = {k: cast(config[k]) for k, cast in specs.CARD_FIELDS.items() if config.get(k) is not None}
    if config.get("do_sample") is False:  # transformers decodes greedily then, whatever temperature says
        return {"temperature": 0.0}
    if not out:
        raise SystemExit(f"infer-bench: the generation config sets none of {', '.join(specs.CARD_FIELDS)}")
    return out


def name(vals: dict) -> str:
    return "model-card:" + ",".join(f"{k}={vals[k]}" for k in sorted(vals))


def resolve(source: str | None, info: dict | None) -> dict:
    """The sampling name for the spec, and what run.json records about it."""
    path = locate(source, info)
    data = path.read_bytes()
    vals = values(json.loads(data))
    return {"sampling": name(vals), "values": vals, "source": source or f"engine: {path}",
            "sha256": hashlib.sha256(data).hexdigest()}
