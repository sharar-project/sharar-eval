"""The spec: what a run sends and how, named by its hash so a run directory holds one spec and a baseline is reused.

A cell is one (corpus, context, dispatch). Short corpora have the single context "short"; long corpora take the spec's
contexts they support. Presets are saved specs; every field can be overridden on the command line.
"""
from __future__ import annotations

import hashlib
import json
from dataclasses import asdict, dataclass, field

VERSION = "infer-bench-v0"  # changes when what a spec sends changes meaning; part of the hash

MEASURES = {"power", "memory"}
SAMPLING = {"greedy": {"temperature": 0.0}}  # named presets; "T,top_p,top_k" is parsed by sampling()


@dataclass(frozen=True)
class Spec:
    corpus: tuple[str, ...]
    context: tuple[str, ...] = ("8k",)
    dispatch: tuple[str, ...] = ("closed:1",)
    sampling: str = "greedy"
    seed: int = 0
    thinking: str = "off"  # on | off | server (send nothing)
    requests_per_stream: int = 4  # a cell at N in flight sends max(min_requests, N x this), so the queue outlasts ramp-up
    min_requests: int = 8
    max_tokens: int | None = None  # replaces every corpus's own cap
    requests: dict = field(default_factory=dict)  # corpus (or "*") -> requests per cell, replacing the rule above
    extra: dict = field(default_factory=dict)  # sent with every request (an engine's own fields)
    duration: int | None = None  # sessions cells: seconds of turns (default 300)
    tool_time: bool = False  # sessions cells: wait each turn's recorded tool time before the conversation's next turn
    measure: tuple[str, ...] = ()  # power, memory: sampled beside the cell (evals/infer_bench/power.py)

    def as_dict(self) -> dict:
        d = asdict(self)
        return {k: list(v) if isinstance(v, tuple) else v for k, v in d.items()}

    def digest(self) -> str:
        d = self.as_dict()
        d.pop("measure")  # sampling power changes nothing the engine sees: a measured run pairs with others
        blob = json.dumps({"version": VERSION, **d}, sort_keys=True).encode()
        return "sha256:" + hashlib.sha256(blob).hexdigest()[:16]


PRESETS = {
    "smoke": {"corpus": ("code", "chat"), "dispatch": ("closed:1", "closed:4"), "requests_per_stream": 2},
    "speed": {"corpus": ("chat", "prose", "code", "math", "ruler", "code-long"), "context": ("8k", "32k", "128k"),
              "dispatch": ("closed:1", "closed:4", "closed:16")},
    "drafter": {"corpus": ("code", "math", "ruler", "code-long"), "context": ("8k", "16k", "32k", "64k", "128k"),
                "dispatch": ("closed:1",)},
    "scheduler": {"corpus": ("chat", "code", "math"), "dispatch": ("closed:1", "closed:4", "closed:16", "closed:64")},
    "cache": {"corpus": ("agent",), "dispatch": ("sessions:8/8", "sessions:32/8", "sessions:64/8"), "duration": 300},
    # Accuracy levels (docs/infer-bench.md#accuracy-levels): every item once at 4 in flight, graded after the run.
    "L1": {"corpus": ("gsm8k", "humaneval", "mgsm", "ruler"), "context": ("16k", "64k"), "dispatch": ("closed:4",),
           "requests": {"gsm8k": 300, "humaneval": 164, "mgsm": 264, "ruler": 24}},
    "L2": {"corpus": ("gsm8k", "humaneval", "mgsm", "ruler"), "context": ("32k", "128k"), "dispatch": ("closed:4",),
           "requests": {"gsm8k": 1319, "humaneval": 164, "mgsm": 2750, "ruler": 120}},
}


def requests(spec: "Spec", corpus: str, n: int) -> int:
    """Requests in a cell: the spec's count for the corpus, else max(min_requests, N x requests_per_stream)."""
    return spec.requests.get(corpus) or spec.requests.get("*") or max(spec.min_requests, n * spec.requests_per_stream)


def build(preset: str | None, **overrides) -> Spec:
    base = dict(PRESETS[preset]) if preset else {}
    base.update({k: v for k, v in overrides.items() if v is not None})
    if "corpus" not in base:
        raise SystemExit("infer-bench: give --preset or --corpus")
    for key in ("corpus", "context", "dispatch", "measure"):
        if key in base:
            base[key] = tuple(base[key])
    for d in base.get("dispatch", ()):
        if d.startswith("sessions:"):
            from evals.infer_bench import sessions
            sessions.parse(d)
        else:
            concurrency(d)
    sampling(base.get("sampling", "greedy"))
    if bad := set(base.get("measure", ())) - MEASURES:
        raise SystemExit(f"infer-bench: --measure takes {', '.join(sorted(MEASURES))}, not {', '.join(sorted(bad))}")
    return Spec(**base)


def concurrency(dispatch: str) -> int:
    """N of `closed:N`: N requests in flight, a finished one's slot refilled at once from the queue."""
    kind, _, n = dispatch.partition(":")
    if kind != "closed" or not n.isdigit() or int(n) < 1:
        raise SystemExit(f"infer-bench: dispatch {dispatch!r} is not closed:N or sessions:S/N (poisson is not built yet)")
    return int(n)


def sampling(name: str) -> dict:
    """Request fields for a sampling name: a preset, or "T,top_p,top_k"."""
    if name in SAMPLING:
        return dict(SAMPLING[name])
    try:
        t, p, k = name.split(",")
        return {"temperature": float(t), "top_p": float(p), "top_k": int(k)}
    except ValueError:
        raise SystemExit(f"infer-bench: sampling {name!r} is not {'|'.join(SAMPLING)} or T,top_p,top_k") from None
