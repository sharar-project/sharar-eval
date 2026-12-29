"""Run a command under Landlock, the kernel's sandbox for unprivileged programs (Linux 6.12 or later).

    python -m evals.infer_bench.jail --rw DIR... --ro PATH... --connect PORT... -- COMMAND

The command reads and runs the system's files and the --ro paths, writes only under the --rw ones, opens TCP connections
only to the --connect ports and cannot signal a process outside. Everything it starts inherits that. Where the kernel
cannot enforce it, nothing runs. UDP is not covered, and /proc and /etc stay readable.
"""
from __future__ import annotations

import ctypes
import os
import struct
import sys

CREATE_RULESET, ADD_RULE, RESTRICT_SELF = 444, 445, 446
PATH, PORT = 1, 2  # rule types
EXECUTE, READ_FILE, READ_DIR = 1, 4, 8
READ, ALL = EXECUTE | READ_FILE | READ_DIR, (1 << 16) - 1
ON_FILES = EXECUTE | 2 | READ_FILE | (1 << 14) | (1 << 15)  # the rights a file, not a directory, can be given
CONNECT = 2
SYSTEM = ("/usr", "/lib", "/bin", "/sbin", "/etc", "/proc", "/sys/devices/system/cpu")
DEVICES = ("/dev/null", "/dev/zero", "/dev/random", "/dev/urandom", "/dev/tty", "/dev/ptmx", "/dev/pts")

libc = ctypes.CDLL(None, use_errno=True)


def call(number: int, *args) -> int:
    r = libc.syscall(number, *args)
    if r < 0:
        e = ctypes.get_errno()
        raise OSError(e, os.strerror(e))
    return r


def abi() -> int:
    """The kernel's Landlock version, 0 without one; restricting network and signals needs 6."""
    try:
        return call(CREATE_RULESET, None, ctypes.c_size_t(0), 1)
    except OSError:
        return 0


def enter(rw: list[str], ro: list[str], connect: list[int]) -> None:
    if (v := abi()) < 6:
        raise SystemExit(f"jail: this kernel's Landlock (version {v}) cannot restrict network and signals: Linux 6.12 can")
    rules = struct.pack("QQQ", ALL, 3, 3)  # every file right, TCP bind and connect, abstract sockets and signals
    fd = call(CREATE_RULESET, rules, ctypes.c_size_t(len(rules)), 0)

    def allow(path: str, rights: int) -> None:
        if not os.path.exists(path):
            return
        p = os.open(path, os.O_PATH | os.O_CLOEXEC)
        call(ADD_RULE, fd, PATH, struct.pack("=Qi", rights if os.path.isdir(path) else rights & ON_FILES, p), 0)
        os.close(p)

    for path in (*SYSTEM, *ro):
        allow(path, READ)
    for path in (*DEVICES, *rw):
        allow(path, ALL)
    for port in connect:
        call(ADD_RULE, fd, PORT, struct.pack("QQ", CONNECT, port), 0)
    libc.prctl(38, 1, 0, 0, 0)  # PR_SET_NO_NEW_PRIVS, which Landlock asks for
    call(RESTRICT_SELF, fd, 0)
    os.close(fd)


def command(rw=(), ro=(), connect=()) -> list[str]:
    """What to put before a command to jail it; this file runs by itself, from any directory."""
    return [sys.executable, os.path.abspath(__file__), "--rw", *map(str, rw), "--ro", *map(str, ro), "--connect", *map(str, connect), "--"]


def main() -> None:
    at = sys.argv.index("--")
    lists: dict[str, list[str]] = {"--rw": [], "--ro": [], "--connect": []}
    key = "--rw"
    for a in sys.argv[1:at]:
        if a in lists:
            key = a
        else:
            lists[key].append(a)
    enter(lists["--rw"], lists["--ro"], [int(p) for p in lists["--connect"]])
    os.execvp(sys.argv[at + 1], sys.argv[at + 1:])


if __name__ == "__main__":
    main()
