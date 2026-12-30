"""The spec: what a run sends and how, named by its hash so a run directory holds one spec and a baseline is reused.

A cell is one (corpus, context, dispatch). Short corpora have the single context "short"; long corpora take the spec's
contexts they support; `cells` instead names the cells one by one (the headline presets). Presets are saved specs;
every field can be overridden on the command line.
"""
from __future__ import annotations

import dataclasses
import hashlib
import json
from dataclasses import asdict, dataclass, field
from pathlib import Path

from evals.infer_bench import graded, hidden

VERSION = "infer-bench-v1"  # changes when what a spec sends changes meaning; part of the hash

MEASURES = {"power", "memory"}
SAMPLING = {"greedy": {"temperature": 0.0}}  # named presets; "T,top_p,top_k" is parsed by sampling()
CARD_FIELDS = {"temperature": float, "top_p": float, "top_k": int, "min_p": float}  # what model-card takes from a config


@dataclass(frozen=True)
class Spec:
    corpus: tuple[str, ...]
    context: tuple[str, ...] = ("8k",)
    dispatch: tuple[str, ...] = ("closed:1",)
    sampling: str = "greedy"
    seed: int = 0
    thinking: str | None = None  # on | off | server (send nothing); None: each corpus's own (corpora.thinking)
    requests_per_stream: int = 4  # a cell at N in flight sends max(min_requests, N x this), so the queue outlasts ramp-up
    min_requests: int = 8
    max_tokens: int | None = None  # replaces every corpus's own cap
    requests: dict = field(default_factory=dict)  # corpus (or "*") -> requests per cell, replacing the rule above
    extra: dict = field(default_factory=dict)  # sent with every request (an engine's own fields)
    duration: int | None = None  # sessions cells: seconds of turns (default 300)
    tool_time: bool = False  # sessions cells: wait each turn's recorded tool time before the conversation's next turn
    split: str = "public"  # public | hidden (evals/infer_bench/hidden.py)
    split_key: str | None = None  # the hidden key's fingerprint (or its membership file's), set by build(): another key sends other items
    cells: tuple[str, ...] = ()  # "corpus context dispatch" each, replacing the corpus x context x dispatch product
    corpus_fields: dict = field(default_factory=dict)  # corpus -> fields replacing the spec's in its cells (thinking)
    measure: tuple[str, ...] = ()  # power, memory: sampled beside the cell (evals/infer_bench/power.py)

    def as_dict(self) -> dict:
        d = asdict(self)
        return {k: list(v) if isinstance(v, tuple) else v for k, v in d.items()}

    def digest(self) -> str:
        d = self.as_dict()
        d.pop("measure")  # sampling power changes nothing the engine sees: a measured run pairs with others
        blob = json.dumps({"version": VERSION, **d}, sort_keys=True).encode()
        return "sha256:" + hashlib.sha256(blob).hexdigest()[:16]


HEADLINES = {name: json.loads((Path(__file__).parents[1] / "workloads" / f"headline{suffix}_v2.json").read_text())
             for name, suffix in (("standard", ""), ("quick", "_quick"))}
HEADLINE = HEADLINES["standard"]


def headline_preset(head: dict) -> dict:
    """The preset that runs exactly a headline's cells."""
    return {"corpus": tuple(dict.fromkeys(c["corpus"] for c in head["cells"])),
            "cells": tuple(f"{c['corpus']} {c['context']} {c['dispatch']}" for c in head["cells"]),
            "corpus_fields": head["corpus_fields"],
            **{k: head[k] for k in ("duration", "requests", "requests_per_stream", "min_requests") if k in head}}


CORE = headline_preset(json.loads((Path(__file__).parents[1] / "workloads" / "core_v1.json").read_text()))
STANDARD, QUICK = headline_preset(HEADLINES["standard"]), headline_preset(HEADLINES["quick"])

PRESETS = {
    # The scored run (core.py): every answer timed and graded. The presets after it are diagnostics.
    "core": CORE,
    # What `infer-bench damage` reads (damage.py): enough text to reject a lossy option in minutes, never to pass one.
    "damage": {"corpus": ("programs", "mgsm", "mmlupro-sampled", "ruler"),
               "cells": ("programs short closed:1", "mgsm short closed:4", "mmlupro-sampled short closed:4", "ruler 32k closed:1"),
               "requests": {"programs": 40, "mgsm": 44, "mmlupro-sampled": 12, "ruler": 4},
               "corpus_fields": {"mmlupro-sampled": {"max_tokens": 2048}}},
    "smoke": {"corpus": ("code", "chat"), "dispatch": ("closed:1", "closed:4"), "requests_per_stream": 2},
    "speed": {"corpus": ("chat", "prose", "code", "math", "ruler", "code-long"), "context": ("8k", "32k", "128k"),
              "dispatch": ("closed:1", "closed:4", "closed:16")},
    "drafter": {"corpus": ("code", "math", "ruler", "code-long"), "context": ("8k", "16k", "32k", "64k", "128k"),
                "dispatch": ("closed:1",)},
    "scheduler": {"corpus": ("chat", "code", "math"), "dispatch": ("closed:1", "closed:4", "closed:16", "closed:64")},
    "long": {"corpus": ("ruler", "code-long", "mrcr", "longproc"), "context": ("8k", "32k", "128k", "256k"),
             "dispatch": ("closed:1",)},
    # The working-set sweep: open conversations sized to 0.5x-4x the engine's KV capacity (--cache-tokens or reported).
    "cache": {"corpus": ("agent",), "dispatch": ("sessions:0.5x/8", "sessions:1x/8", "sessions:2x/8", "sessions:4x/8"),
              "duration": 300},
    # Correctness under pressure: the same items unloaded and at 64 in flight, paired by `infer-bench pressure`.
    "pressure": {"corpus": ("gsm8k", "humaneval"), "dispatch": ("closed:1", "closed:64"),
                 "requests": {"gsm8k": 300, "humaneval": "all"}},
    # Accuracy levels (docs/infer-bench.md#accuracy-levels): every item once at 4 in flight, graded after the run.
    # "all" is the split's whole pool: a count of the whole corpus would send a hidden key's public ~80% twice over.
    "L1": {"corpus": ("gsm8k", "humaneval", "mgsm", "ruler"), "context": ("16k", "64k"), "dispatch": ("closed:4",),
           "requests": {"gsm8k": 300, "humaneval": "all", "mgsm": 264, "ruler": 24}},
    "L2": {"corpus": ("gsm8k", "humaneval", "mgsm", "mbpp", "mmlupro", "ifeval", "ruler", "mmlupro-think", "mmlupro-sampled"),
           "context": ("32k", "128k"),
           "dispatch": ("closed:4",), "requests": {"gsm8k": "all", "humaneval": "all", "mgsm": "all", "mbpp": "all",
                                                   "mmlupro": "all", "ifeval": "all", "ruler": 120,
                                                   "mmlupro-think": 280, "mmlupro-sampled": 280}},
    # Every item once of the corpora L2 lacks (MRCR's and LongProc's pools also differ by context).
    "L3": {"corpus": ("gpqa", "gpqa-sampled", "ruler", "mrcr", "longproc", "math500"), "context": ("32k", "128k"),
           "dispatch": ("closed:4",), "requests": {"gpqa": "all", "gpqa-sampled": "all", "ruler": 120, "mrcr": "all", "longproc": "all",
                                                   "math500": "all"}},
    # The scorecard's headline cells (evals/workloads/headline_v2.json); rsi runs them on the hidden split.
    "standard": STANDARD,
    "rsi": {**STANDARD, "split": "hidden"},
    # The quick headline (headline_quick_v2.json): an RSI inner loop, gated at L1.
    "quick": QUICK,
    "rsi-quick": {**QUICK, "split": "hidden"},
}


def sized(short: tuple[str, ...], contexts: tuple[str, ...], levels: tuple[str, ...], agents: tuple[str, ...], requests: dict) -> dict:
    return {"corpus": (*short, *LONG_TEXT, "longproc", "claude-code"), "requests": requests, "measure": ("memory",),
            "corpus_fields": {**{c: {"thinking": "on", "sampling": "1.0,0.95,20", "max_tokens": 2048} for c in short},
                              "code-long": {"max_tokens": 2048}, "claude-code": {"thinking": "on"}},
            "cells": (*(f"{c} short closed:1" for c in short), *(f"{c} {x} closed:1" for c in LONG_TEXT for x in contexts),
                      *(f"longproc {x} closed:1" for x in levels), *(f"claude-code replay agents:{a}" for a in agents))}


LONG_TEXT = ("code-long", "ruler", "mrcr")
# `run --size`: the performance part, read by perf.py. The speed table one request at a time (short texts as people use
# the models: thinking on, sampled), then the load sweep.
SIZES = {
    "quick": sized(("chat", "code", "math"), ("8k", "64k"), ("out2k",), ("1/24", "4/10", "16/5"),
                   {"*": 8, "ruler": 16, "mrcr": 12}),
    "full": sized(("chat", "code", "math"), ("8k", "32k", "128k", "256k"), ("out0.5k", "out2k", "out8k"),
                  ("1/60", "4/30", "16/12", "64/5"), {"*": 16, "ruler": 24, "math": 8}),
}


def requests(spec: "Spec", corpus: str, n: int) -> int | None:
    """Requests in a cell: the spec's count for the corpus, else max(min_requests, N x requests_per_stream). None for
    "all": every item of the cell's pool once."""
    count = spec.requests.get(corpus) or spec.requests.get("*") or max(spec.min_requests, n * spec.requests_per_stream)
    return None if count == "all" else count


def build(preset: str | None, size: str | None = None, **overrides) -> Spec:
    base = dict(SIZES[size] if size else PRESETS[preset] if preset else {})
    base.update({k: v for k, v in overrides.items() if v is not None})
    if "corpus" not in base:
        raise SystemExit("infer-bench: give --preset or --corpus")
    for key in ("corpus", "context", "dispatch", "cells", "measure"):
        if key in base:
            base[key] = tuple(base[key])
    for c in base.get("cells", ()):
        if len(c.split()) != 3:
            raise SystemExit(f"infer-bench: cell {c!r} is not 'corpus context dispatch'")
    k = hidden.key()
    hidden.select([], base.get("split", "public"), k)  # refuses an unknown split, or hidden without its key
    base["split_key"] = hidden.split_key(k)
    for d in (*base.get("dispatch", ()), *(c.split()[2] for c in base.get("cells", ()))):
        if d.startswith("sessions:"):
            from evals.infer_bench import sessions
            sessions.parse(d)
        elif d.startswith("agents:"):
            from evals.infer_bench import agents
            agents.parse(d)
        elif d.startswith("poisson:"):
            poisson(d)
        else:
            concurrency(d)
    sampling(base.get("sampling", "greedy"))
    if bad := set(base.get("measure", ())) - MEASURES:
        raise SystemExit(f"infer-bench: --measure takes {', '.join(sorted(MEASURES))}, not {', '.join(sorted(bad))}")
    return Spec(**base)


def for_corpus(spec: Spec, corpus: str) -> Spec:
    """The spec a corpus's cells run with: its corpus_fields applied, then the mode a variant is defined by."""
    fields = {**spec.corpus_fields.get(corpus, {}), **graded.VARIANTS.get(corpus, (None, {}))[1]}
    return dataclasses.replace(spec, **fields) if fields else spec


def concurrency(dispatch: str) -> int:
    """N of `closed:N`: N requests in flight, a finished one's slot refilled at once from the queue."""
    kind, _, n = dispatch.partition(":")
    if kind != "closed" or not n.isdigit() or int(n) < 1:
        raise SystemExit(f"infer-bench: dispatch {dispatch!r} is not closed:N, agents:N/T[p], agents:N/Kq, sessions:S/N or poisson:RATE[/MAX]")
    return int(n)


POISSON_MAX = 64  # in-flight cap of poisson:RATE: one thread per request in flight, so an overloaded engine is bounded


def poisson(dispatch: str) -> tuple[float, int]:
    """RATE and MAX of `poisson:RATE[/MAX]`: open-loop arrivals at RATE requests a second, at most MAX in flight."""
    try:
        kind, _, rest = dispatch.partition(":")
        rate, _, cap = rest.partition("/")
        r, m = float(rate), int(cap) if cap else POISSON_MAX
        assert kind == "poisson" and 0 < r < float("inf") and m >= 1
        return r, m
    except (ValueError, AssertionError):
        raise SystemExit(f"infer-bench: dispatch {dispatch!r} is not poisson:RATE[/MAX] with RATE > 0, MAX >= 1") from None


def sampling(name: str) -> dict:
    """Request fields for a sampling name: a preset, "T,top_p,top_k", or "model-card:k=v,..." as the run resolved it
    from the checkpoint's generation config (modelcard.py), so the values are in the spec's hash."""
    if name in SAMPLING:
        return dict(SAMPLING[name])
    if name == "model-card":
        raise SystemExit("infer-bench: sampling model-card is resolved by `infer-bench run` (--generation-config)")
    if name.startswith("model-card:"):
        try:
            pairs = [x.split("=") for x in name.split(":", 1)[1].split(",") if x]
            return {k: CARD_FIELDS[k](v) for k, v in pairs}
        except (KeyError, ValueError):
            raise SystemExit(f"infer-bench: sampling {name!r} is not model-card:k=v,... over {', '.join(CARD_FIELDS)}") from None
    try:
        t, p, k = name.split(",")
        return {"temperature": float(t), "top_p": float(p), "top_k": int(k)}
    except ValueError:
        raise SystemExit(f"infer-bench: sampling {name!r} is not {'|'.join(SAMPLING)}, model-card or T,top_p,top_k") from None
