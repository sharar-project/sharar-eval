"""What a run sends: a configuration's loads over one set of sessions, named by a hash. Runs compare only under one hash."""
from __future__ import annotations

import hashlib
import json
from dataclasses import asdict, dataclass, field

VERSION = "infer-bench-v1"  # changes when what a spec sends changes meaning; part of the hash
KINDS = ("new", "mixed", "copied")  # of session, by the work asked for, from the least copying to the most
BANDS = ((1, 8), (16, 32), (64, 128))  # K tokens a session's last prompt was planned to have


@dataclass(frozen=True)
class Load:
    """`agents` at work at once. Realistic: whole sessions in order, with their pauses, `turns` scored turns an agent.
    Fixed (`sessions` set): the same turns at any number of agents, `turns` of each of up to `sessions` sessions."""
    agents: int
    turns: int
    sessions: int | None = None
    context: int | None = None  # K tokens: score the turn nearest to it, instead of turns from all through the session
    kind: str | None = None
    lengths: tuple[int, int] | None = None

    @property
    def group(self) -> str:
        """The frontier this load is a point of."""
        if not self.sessions:
            return "realistic"
        return f"{self.context}k context" if self.context else f"{self.kind} {self.lengths[0]}k-{self.lengths[1]}k"

    @property
    def name(self) -> str:
        return f"{self.group.replace(' ', '-')}-{self.agents}"


@dataclass(frozen=True)
class Spec:
    config: str
    set: str  # the sha256 of the sessions
    loads: tuple[Load, ...]
    pause_cap: float = 300.0  # seconds; a longer pause keeps a run waiting and leaves the cache as this one does
    seed: int = 0
    sampling: tuple[float, float, int] = (1.0, 0.95, 20)  # temperature, top_p, top_k
    thinking: str = "on"  # on | off | server (send nothing)
    extra: dict = field(default_factory=dict)  # sent with every request

    def digest(self) -> str:
        return "sha256:" + hashlib.sha256(json.dumps({"version": VERSION, **asdict(self)}, sort_keys=True).encode()).hexdigest()[:16]


REALISTIC = {"rsi": ((4, 6), (16, 4)), "full": ((4, 8), (16, 4), (64, 3), (128, 2))}  # (agents, scored turns each)
RSI_PAUSE_CAP = 60.0  # most of a person's pauses are longer, and a run would be mostly waiting


def loads(config: str, batch: tuple[int, ...], context: tuple[int, ...]) -> tuple[Load, ...]:
    if config == "fixed":
        return tuple(Load(n, 1, sessions=16, context=c) for c in context for n in batch)
    out = [Load(n, t) for n, t in REALISTIC[config]]
    if config == "full":
        out += [Load(n, 2, sessions=16, kind=k, lengths=b) for b in BANDS for k in KINDS for n in (1, 4, 16)]
    return tuple(out)
