"""The baseline store: finished runs kept by spec hash, so a baseline from main runs once per spec and every candidate
of that spec is compared against it.

A stored run is a copy of its run directory at `<store>/<spec hash>/<engine>-<key>/`, key a digest of its engine
version and model; its run.json is the index (spec hash, engine, engine_version, model), so the store needs no other
file. A run is stored only when every cell of its spec has finished, and a lookup matches the spec hash exactly: a
baseline of another spec is never reused, whatever else it shares.

    sharar-eval infer-bench run --url URL --preset L1 --engine hibana --engine-version main@abc --save-baseline --out runs/ib/l1
    sharar-eval infer-bench compare runs/ib/l1-cand          # the base: the stored run of the candidate's spec
"""
from __future__ import annotations

import hashlib
import json
import shutil
from pathlib import Path

KEYS = ("spec_hash", "engine", "engine_version", "model")


def default_store() -> Path:
    from evals import datasets
    return datasets.results_root() / "infer-bench" / "baselines"


def meta(run_dir: Path) -> dict:
    path = Path(run_dir) / "run.json"
    if not path.exists():
        raise SystemExit(f"infer-bench: {run_dir} is not a run directory (no run.json)")
    return json.loads(path.read_text())


def entry(store: Path, m: dict) -> Path:
    key = hashlib.sha256(json.dumps([m.get("engine_version") or "", m["model"]]).encode()).hexdigest()[:12]
    return Path(store) / m["spec_hash"].removeprefix("sha256:") / f"{m['engine']}-{key}"


def unfinished(run_dir: Path) -> list[str]:
    """The cells of the run's spec that have no cell.json."""
    from evals.infer_bench import run, spec
    m = meta(run_dir)
    s = spec.Spec(**{k: tuple(v) if isinstance(v, list) else v for k, v in m["spec"].items()})
    if s.digest() != m["spec_hash"]:
        raise SystemExit(f"infer-bench: {run_dir}/run.json's spec does not hash to its spec_hash")
    return [n for c in run.cells(s) if not (Path(run_dir) / "cells" / (n := run.cell_name(*c)) / "cell.json").exists()]


def save(store: Path, run_dir: Path) -> Path:
    """Copy a finished run into the store; a run already stored under its key is kept as it is."""
    m = meta(run_dir)
    if missing := unfinished(run_dir):
        raise SystemExit(f"infer-bench: {run_dir} has unfinished cells ({', '.join(missing)}); finish it before saving")
    dest = entry(store, m)
    if (dest / "run.json").exists():
        return dest
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = Path(store) / f".{dest.parent.name}-{dest.name}.partial"  # outside the hash directories: never found
    shutil.rmtree(tmp, ignore_errors=True)
    shutil.copytree(run_dir, tmp)
    tmp.rename(dest)
    return dest


def find(store: Path, spec_hash: str, **want) -> list[Path]:
    """Stored runs of exactly this spec hash whose other index fields equal the given ones (None: any)."""
    root = Path(store) / spec_hash.removeprefix("sha256:")
    out = []
    for path in sorted(root.glob("*/run.json")):
        m = json.loads(path.read_text())
        if m.get("spec_hash") == spec_hash and all(v is None or m.get(k) == v for k, v in want.items()):
            out.append(path.parent)
    return out


def base_for(store: Path, cand_dir: Path, engine_version: str | None = None) -> Path:
    """The stored baseline of a candidate run: same spec hash, engine and model, not the candidate itself."""
    m = meta(cand_dir)
    found = [p for p in find(store, m["spec_hash"], engine=m["engine"], model=m["model"], engine_version=engine_version)
             if meta(p) != m]  # a copy of the candidate itself has its run.json
    if not found:
        raise SystemExit(f"infer-bench: no baseline of spec {m['spec_hash']} ({m['engine']}, {m['model']}) in {store}; "
                         "run the base with `infer-bench run ... --save-baseline` or give it")
    if len(found) > 1:
        versions = ", ".join(repr(meta(p).get("engine_version")) for p in found)
        raise SystemExit(f"infer-bench: {len(found)} baselines of spec {m['spec_hash']} in {store} ({versions}); "
                         "choose one with --base-version")
    return found[0]
