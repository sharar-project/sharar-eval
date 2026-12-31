"""What the engine holds at its peak, read alike for every engine on this machine.

What the NVIDIA driver charges to each process computing on the GPU (weights, extra copies, drafter, K/V cache, buffers; a
GB10 reports this per process though not in total), plus the unshared and shared host memory of those processes and, with
--engine-pid (the server's top process), of that process and all it started. File pages are left out: the system takes
them back. Any other program on the GPU is counted too.
"""
from __future__ import annotations

import re
import subprocess
import threading
from pathlib import Path

GPU_PROCESSES = ["nvidia-smi", "--query-compute-apps=pid,used_memory", "--format=csv,noheader,nounits"]


def host_mb(status: str) -> float:
    """Resident memory the system cannot take back: anonymous and shared pages, not file pages."""
    return sum(int(x) for x in re.findall(r"^Rss(?:Anon|Shmem):\s+(\d+) kB", status, re.M)) / 1024


def descendants(proc: Path, root: int) -> set[int]:
    children: dict[int, list[int]] = {}
    for p in proc.glob("[0-9]*/stat"):
        try:
            children.setdefault(int(p.read_text().rpartition(")")[2].split()[1]), []).append(int(p.parent.name))
        except (OSError, IndexError, ValueError):  # it ended meanwhile
            continue
    out, todo = set(), [root]
    while todo:
        out.add(pid := todo.pop())
        todo += [c for c in children.get(pid, []) if c not in out]
    return out


def gpu_processes() -> dict[int, float] | None:
    """MiB the driver charges to each process computing on the GPU; None where it does not say."""
    try:
        text = subprocess.run(GPU_PROCESSES, capture_output=True, text=True, timeout=10, check=True).stdout
        return {int(pid): float(mb) for pid, mb in (line.split(",") for line in text.splitlines() if line.strip())}
    except (OSError, subprocess.SubprocessError, ValueError):  # no nvidia-smi, or "[N/A]"
        return None


class Sampler:
    """`with Sampler(pid) as s: ...`, then `s.gib`: the peak, None where nothing could be read."""

    def __init__(self, pid: int | None = None, proc: Path = Path("/proc")):
        self.pid, self.proc, self.gib = pid, proc, None
        self.stop, self.thread = threading.Event(), threading.Thread(target=self.poll, daemon=True)

    def __enter__(self):
        self.thread.start()
        return self

    def __exit__(self, *exc) -> None:
        self.stop.set()
        self.thread.join(timeout=15)

    def poll(self) -> None:
        while gpu := gpu_processes():
            total = sum(gpu.values())
            for pid in set(gpu) | (descendants(self.proc, self.pid) if self.pid else set()):
                try:
                    total += host_mb((self.proc / str(pid) / "status").read_text())
                except OSError:  # gone
                    pass
            self.gib = max(self.gib or 0, round(total / 1024, 2))
            if self.stop.wait(1.0):
                return
