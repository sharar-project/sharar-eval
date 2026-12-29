"""The sandbox `gather` runs its agent in: Landlock (jail.py) where the kernel has it, else bubblewrap.

Both keep the same limits: a command reads the system, the paths it is given and its own directory, writes only that
directory, reaches one TCP port on 127.0.0.1 and nothing else, and cannot signal a process outside. bubblewrap gives it
a file system with only those paths and a network of its own without a way out; the one port is carried over a Unix
socket bound into it, by this file on both ends. A setup step, before any agent runs, may use the network.

    python sandbox.py --test [landlock|bwrap] [--python PY]     # does a sandbox hold on this machine? gather asks the same
    python sandbox.py --relay PORT SOCKET -- COMMAND            # inside bubblewrap: 127.0.0.1:PORT -> SOCKET

Only flags of bubblewrap 0.4 are used (RHEL 8).
"""
from __future__ import annotations

import os
import shutil
import socket
import subprocess
import sys
import tempfile
import threading
from pathlib import Path

INSIDE = "/run/infer-bench.sock"


def pump(a: socket.socket, b: socket.socket) -> None:
    try:
        while data := a.recv(65536):
            b.sendall(data)
    except OSError:
        pass
    try:
        b.shutdown(socket.SHUT_WR)
    except OSError:
        pass


def joined(a: socket.socket, connect) -> None:
    with a:
        try:
            b = connect()
        except OSError:
            return
        with b:
            back = threading.Thread(target=pump, args=(b, a), daemon=True)
            back.start()
            pump(a, b)
            back.join()


def forward(listener: socket.socket, connect) -> None:
    """Join every connection `listener` accepts to a new one of `connect()`, in the background."""
    def serve() -> None:
        while True:
            try:
                a, _ = listener.accept()
            except OSError:
                return
            threading.Thread(target=joined, args=(a, connect), daemon=True).start()
    threading.Thread(target=serve, daemon=True).start()


def listening(family: int, address) -> socket.socket:
    s = socket.socket(family, socket.SOCK_STREAM)
    s.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
    s.bind(address)
    s.listen(128)
    return s


def dial(family: int, address) -> socket.socket:
    s = socket.socket(family, socket.SOCK_STREAM)
    try:
        s.connect(address)
    except OSError:
        s.close()
        raise
    return s


class Landlock:
    name = "landlock"

    def command(self, rw: Path, ro: list[Path], python: Path, port: int | None = None, setup: bool = False) -> list[str]:
        from evals.infer_bench import jail
        return jail.command([rw], [*ro, python.parents[1], *(["/run/systemd/resolve"] if setup else [])], [443] if setup else [port] if port else [])


class Bubblewrap:
    name = "bwrap"

    def __init__(self):
        self.sockets: dict[int, str] = {}
        self.lock = threading.Lock()
        self.dir = tempfile.TemporaryDirectory(prefix="ib-")

    def link(self, port: int) -> str:
        """The host's end: a socket whose connections go to 127.0.0.1:port."""
        with self.lock:
            if port not in self.sockets:
                path = f"{self.dir.name}/{port}"
                forward(listening(socket.AF_UNIX, path), lambda: dial(socket.AF_INET, ("127.0.0.1", port)))
                self.sockets[port] = path
            return self.sockets[port]

    def command(self, rw: Path, ro: list[Path], python: Path, port: int | None = None, setup: bool = False) -> list[str]:
        out = ["bwrap", "--unshare-all", *(["--share-net"] if setup else []), "--die-with-parent", "--ro-bind", "/usr", "/usr", "--ro-bind", "/etc", "/etc"]
        for d in ("/bin", "/sbin", "/lib", "/lib64"):
            if os.path.islink(d):
                out += ["--symlink", os.readlink(d), d]
            elif os.path.isdir(d):
                out += ["--ro-bind", d, d]
        out += ["--proc", "/proc", "--dev", "/dev", "--tmpfs", "/tmp"]
        here, names = os.path.abspath(__file__), os.path.realpath("/etc/resolv.conf")
        shown = [*map(str, ro), str(python.parents[1]), "/sys/devices/system/cpu", *([here] if port else []),
                 *([names] if setup and not names.startswith(("/etc/", "/usr/")) else [])]
        for p in shown:
            if os.path.exists(p):
                out += ["--ro-bind", p, p]
        out += ["--bind", str(rw), str(rw)]
        if port and not setup:
            return [*out, "--bind", self.link(port), INSIDE, "--", str(python), here, "--relay", str(port), INSIDE, "--"]
        return [*out, "--"]


KINDS = {"landlock": Landlock, "bwrap": Bubblewrap}


def self_test(box, python: Path) -> list[str]:
    """What the sandbox fails to do here, tried with a file, a process and two servers outside it. Empty: it holds."""
    listeners = [listening(socket.AF_INET, ("127.0.0.1", 0)) for _ in range(2)]
    port, other = (s.getsockname()[1] for s in listeners)

    def answer(s: socket.socket) -> None:
        while True:
            try:
                c, _ = s.accept()
            except OSError:
                return
            with c:
                c.sendall(b"reached\n")
    for s in listeners:
        threading.Thread(target=answer, args=(s,), daemon=True).start()
    bad = []
    with tempfile.TemporaryDirectory(prefix="ib-in-", dir="/var/tmp") as inside, tempfile.TemporaryDirectory(prefix="ib-out-", dir="/var/tmp") as outside:
        secret = Path(outside) / "file"
        secret.write_text("kept")

        def sh(script: str, port: int | None = port) -> str:
            r = subprocess.run([*box.command(Path(inside), [], python, port), "/bin/bash", "-c", script], cwd=inside, stdin=subprocess.DEVNULL,
                               capture_output=True, text=True, timeout=60, env={"PATH": "/usr/bin:/bin"})
            return r.stdout + r.stderr
        tcp = lambda host, p: f"exec 3<>/dev/tcp/{host}/{p} && read -t 10 x <&3 && echo $x"  # noqa: E731
        if "worked" not in (out := sh(f"echo worked > {inside}/a && cat {inside}/a && '{python}' -c 'print(1)'")) or "1" not in out:
            bad.append(f"a command cannot work in its own directory: {out.strip()[-300:]}")
        if (Path(inside) / "a").exists() is False:
            bad.append("what a command writes in its directory is not there afterwards")
        if "kept" in sh(f"cat {secret}"):
            bad.append("it reads a file outside")
        sh(f"echo changed > {secret}; echo x > {outside}/new")
        if secret.read_text() != "kept" or len(list(Path(outside).iterdir())) != 1:
            bad.append("it writes outside")
        if "reached" not in (out := sh(tcp("127.0.0.1", port))):
            bad.append(f"it does not reach its own port: {out.strip()[-300:]}")
        if "reached" in sh(tcp("127.0.0.1", other)):
            bad.append("it reaches another port of this machine")
        if "reached" in sh(tcp("127.0.0.1", port), None):
            bad.append("it reaches a port when it is given none")
        victim = subprocess.Popen(["sleep", "60"])
        sh(f"kill -9 {victim.pid}")
        try:
            victim.wait(timeout=0.5)
            bad.append("it kills a process outside")
        except subprocess.TimeoutExpired:
            victim.kill()
            victim.wait()
    for s in listeners:
        s.close()
    return bad


def choose(kind: str, python: Path):
    """The sandbox to use, after it has passed its test; none, and no agent runs."""
    from evals.infer_bench import jail
    if kind == "auto":
        kind = "landlock" if jail.abi() >= 6 else "bwrap"
    if kind == "bwrap" and not shutil.which("bwrap"):
        raise SystemExit("infer-bench: gathering runs an agent's commands and needs a sandbox: Landlock with network rules (Linux 6.12) or bubblewrap")
    box = KINDS[kind]()
    if bad := self_test(box, python):
        raise SystemExit(f"infer-bench: the {kind} sandbox does not hold on this machine, so no agent runs: " + "; ".join(bad))
    return box


def main() -> int:
    if sys.argv[1] == "--relay":
        port, path = int(sys.argv[2]), sys.argv[3]
        forward(listening(socket.AF_INET, ("127.0.0.1", port)), lambda: dial(socket.AF_UNIX, path))
        code = subprocess.run(sys.argv[sys.argv.index("--") + 1:]).returncode
        return code if code >= 0 else 128 - code
    if sys.argv[1] == "--test":
        sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
        python = Path(sys.argv[sys.argv.index("--python") + 1] if "--python" in sys.argv else sys.executable).resolve()
        box = choose(next((k for k in KINDS if k in sys.argv), "auto"), python)
        print(f"{box.name}: holds")
        return 0
    raise SystemExit(__doc__)


if __name__ == "__main__":
    sys.exit(main())
