"""Power and memory sampled through a cell (`--measure power,memory`), in a background thread, so a cell reports
tok/J and peak memory beside its speed.

Sources, the first present on the machine:
- NVIDIA: `nvidia-smi --id=0 --query-gpu=power.draw,memory.used -lms 200` (the first GPU's power draw).
  A GB10 shares memory between CPU and GPU and reports memory.used as [N/A]: memory then comes from /proc/meminfo
  (MemTotal - MemAvailable, the whole machine).
- Jetson: `tegrastats --interval 200` (VDD_IN or POM_5V_IN, the module's input power, and RAM used).
- macOS: `powermetrics -i 200 --samplers cpu_power,gpu_power` (combined CPU, GPU and ANE power; needs root).
With `--engine-pid`, the engine process's resident memory (/proc/PID/status VmRSS) is sampled too. Energy is the
trapezoid integral of the power samples over the cell; a source that is missing gives "not exposed" (None).

`engine_memory_gib` is what the engine itself held at its peak, read alike for every engine on an NVIDIA machine: what
the driver charges to each process computing on the GPU (weights, extra copies, drafter, K/V cache, graphs, buffers; a
GB10 reports this per process though not in total), plus the unshared and shared host memory of those processes and,
with --engine-pid (the server's top process), of that process and all it started. File pages are left out: the system
takes them back. Any other program on the GPU is counted too, so `gpu_processes` says how many there were.
"""
from __future__ import annotations

import re
import shutil
import subprocess
import sys
import threading
import time
from pathlib import Path

INTERVAL_MS = 200


def number(text: str) -> float | None:
    try:
        return float(text.strip())
    except ValueError:  # "[N/A]", "[Not Supported]"
        return None


def parse_nvidia(line: str) -> tuple[float | None, float | None]:
    """(watts, MiB used) from one `power.draw,memory.used` csv line, noheader, nounits."""
    parts = line.split(",")
    if len(parts) < 2:
        return None, None
    return number(parts[0]), number(parts[1])


def parse_tegrastats(line: str) -> tuple[float | None, float | None]:
    power = re.search(r"\b(?:VDD_IN|POM_5V_IN) (\d+)(?:mW)?/", line)
    ram = re.search(r"\bRAM (\d+)/\d+MB", line)
    return (int(power.group(1)) / 1000 if power else None), (float(ram.group(1)) if ram else None)


def parse_powermetrics(line: str) -> tuple[float | None, float | None]:
    m = re.search(r"Combined Power \(CPU \+ GPU(?: \+ ANE)?\): (\d+) mW", line)
    return (int(m.group(1)) / 1000 if m else None), None


def meminfo_used_mb(text: str) -> float | None:
    fields = {k: int(v.split()[0]) for k, _, v in (line.partition(":") for line in text.splitlines()) if v.strip()}
    if "MemTotal" not in fields or "MemAvailable" not in fields:
        return None
    return (fields["MemTotal"] - fields["MemAvailable"]) / 1024


def rss_mb(status: str) -> float | None:
    m = re.search(r"^VmRSS:\s+(\d+) kB", status, re.M)
    return int(m.group(1)) / 1024 if m else None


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


GPU_PROCESSES = ["nvidia-smi", "--query-compute-apps=pid,used_memory", "--format=csv,noheader,nounits"]


def gpu_processes() -> dict[int, float] | None:
    """MiB the driver charges to each process computing on the GPU; None where it does not say."""
    try:
        text = subprocess.run(GPU_PROCESSES, capture_output=True, text=True, timeout=10, check=True).stdout
    except (OSError, subprocess.SubprocessError):
        return None
    rows = [line.split(",") for line in text.splitlines() if line.strip()]
    got = {int(pid): number(mb) for pid, mb in rows}
    return None if None in got.values() else got


def source() -> tuple[str, list[str], callable] | None:
    """The platform's sampler: (name, command, line parser), or None."""
    if shutil.which("nvidia-smi"):
        return ("nvidia-smi", ["nvidia-smi", "--id=0", "--query-gpu=power.draw,memory.used",
                               "--format=csv,noheader,nounits", f"-lms={INTERVAL_MS}"], parse_nvidia)
    if shutil.which("tegrastats"):
        return "tegrastats", ["tegrastats", "--interval", str(INTERVAL_MS)], parse_tegrastats
    if sys.platform == "darwin" and shutil.which("powermetrics"):
        return ("powermetrics", ["powermetrics", "-i", str(INTERVAL_MS), "--samplers", "cpu_power,gpu_power"],
                parse_powermetrics)
    return None


def energy_j(samples: list[tuple[float, float]]) -> float | None:
    """Trapezoid integral of (time s, watts) samples."""
    if len(samples) < 2:
        return None
    return sum((t1 - t0) * (w0 + w1) / 2 for (t0, w0), (t1, w1) in zip(samples, samples[1:]))


class Sampler:
    """`with Sampler(measure, pid) as s: ...` then `s.summary(output_tokens)`. measure holds "power", "memory"."""

    def __init__(self, measure, pid: int | None = None, platform=None, proc: Path = Path("/proc")):
        self.measure, self.pid, self.proc = set(measure), pid, proc
        self.platform = platform if platform is not None else (source() if self.measure else None)
        self.power: list[tuple[float, float]] = []
        self.device_mb: list[float] = []
        self.system_mb: list[float] = []
        self.rss: list[float] = []
        self.engine_mb: list[float] = []
        self.gpu_pids: set[int] = set()
        self.stop = threading.Event()
        self.threads: list[threading.Thread] = []
        self.process = None

    def __enter__(self):
        if self.platform:
            _, cmd, _ = self.platform
            try:
                self.process = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, text=True)
                self.threads.append(threading.Thread(target=self.read_tool, daemon=True))
            except OSError:
                self.process = None
        if "memory" in self.measure and (self.proc / "meminfo").exists():
            self.threads.append(threading.Thread(target=self.poll_proc, daemon=True))
            self.threads.append(threading.Thread(target=self.poll_engine, daemon=True))
        for t in self.threads:
            t.start()
        return self

    def __exit__(self, *exc):
        self.stop.set()
        if self.process:
            self.process.terminate()
            try:
                self.process.wait(timeout=5)
            except subprocess.TimeoutExpired:
                self.process.kill()
        for t in self.threads:
            t.join(timeout=5)
        return False

    def read_tool(self) -> None:
        _, _, parse = self.platform
        for line in self.process.stdout:
            w, m = parse(line)
            if w is not None:
                self.power.append((time.monotonic(), w))
            if m is not None:
                self.device_mb.append(m)

    def poll_proc(self) -> None:
        while True:
            try:
                if (used := meminfo_used_mb((self.proc / "meminfo").read_text())) is not None:
                    self.system_mb.append(used)
                if self.pid and (r := rss_mb((self.proc / str(self.pid) / "status").read_text())) is not None:
                    self.rss.append(r)
            except OSError:  # the engine exited
                pass
            if self.stop.wait(INTERVAL_MS / 1000):
                return

    def poll_engine(self) -> None:
        while gpu := gpu_processes():
            total = sum(gpu.values())
            for pid in set(gpu) | (descendants(self.proc, self.pid) if self.pid else set()):
                try:
                    total += host_mb((self.proc / str(pid) / "status").read_text())
                except OSError:  # another user's container, or gone
                    pass
            self.engine_mb.append(total)
            self.gpu_pids |= set(gpu)
            if self.stop.wait(1.0):
                return

    def summary(self, output_tokens: int | None) -> dict:
        out = {}
        if "power" in self.measure:
            e = energy_j(self.power)
            out.update(power_source=self.platform[0] if self.power else None,
                       power_w_mean=round(e / (self.power[-1][0] - self.power[0][0]), 2) if e else None,
                       energy_j=round(e, 2) if e else None,
                       tok_per_j=round(output_tokens / e, 4) if e and output_tokens else None)
        if "memory" in self.measure:
            # a device that reports its own memory is the figure to quote; unified memory falls back to the machine's
            peak, where = ((max(self.device_mb), self.platform[0]) if self.device_mb
                           else (max(self.system_mb), "system") if self.system_mb else (None, None))
            out.update(peak_memory_mb=round(peak, 1) if peak is not None else None, memory_source=where,
                       peak_rss_mb=round(max(self.rss), 1) if self.rss else None,
                       engine_memory_gib=round(max(self.engine_mb) / 1024, 2) if self.engine_mb else None,
                       gpu_processes=len(self.gpu_pids) or None)
        return out
