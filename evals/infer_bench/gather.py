"""Make a set of long coding sessions for a model: Claude Code at work on real repositories, the model playing its user.

    sharar-eval infer-bench gather --url URL --out SET [--sessions 8] [--parallel 4] [--tokens 235000]
    sharar-eval infer-bench run --url URL --corpus traces:SET --dispatch agents:1/24,agents:4/10 ...

A session is one evolving piece of work in one repository of projects.json, started from a real issue. The user is a
second conversation with the same model (or --user-url's) that sees what a person at the terminal would: its own
messages, the agent's closing message and which files changed. It writes the opening request and every later one,
after what just happened; what kind of message comes next (its moves) is drawn from a seeded list, so that sessions do not
drift into one habit. --kind sets the work the user asks for, and with it how much the replies copy: `new` (designs,
explanations, new modules), `mixed` (a developer's day, from an issue on) or `copied` (files rewritten, moved and
renamed with their text kept). The kind is a session's level; the copied share is reported beside it and decides nothing. Its replies are not part of the recording. The session ends when a
prompt reaches --tokens or the agent has no room for another; nothing is compacted on the way.

The agent runs in a sandbox (sandbox.py: Landlock or bubblewrap): it writes only to its session's directory, reads the
system and that directory, and connects only to its recording proxy. Nothing runs where the sandbox fails its own test.
Commits after the issue's are cut from the repository's history, so the fix is not there to be found.
`prepare` (clone, virtual environment, the project's own dependencies) needs the network, the session does not.

The set (`SET/sessions.jsonl`, `manifest.json`) holds each conversation once with a row a turn: the messages it had, the
tokens of the reply, how much of the reply copies its context (copying.py), and what came next: a tool, with the seconds it
took, or the user. The
history keeps the model's thinking, as the agent sent it back. The home directory, user and host names of the
machine are replaced. The raw recordings stay in SET/rec; a session that is there is not recorded again, and one that
ended early (a timeout, a failed agent) stays out of the set. projects.json lists one task a repository, in the order
they are used: the first 64 make the full set, those after it replace the ones that ended early.
"""
from __future__ import annotations

import getpass
import gzip
import hashlib
import json
import os
import random
import re
import shlex
import shutil
import signal
import socket
import subprocess
import threading
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from evals import agent_traffic
from evals.infer_bench import anthropic, copying, sandbox

PROJECTS = Path(__file__).with_name("projects.json")
TOOLS = "Bash,Read,Edit,Write,Glob,Grep,TodoWrite"
# What the repositories' tests and build backends import; a commit's own metadata seldom lists it.
PACKAGES = ("pytest<8", "setuptools<66", "wheel", "setuptools_scm<8", "hatchling", "hatch-vcs", "hatch-fancy-pypi-readme", "flit_core",
            "poetry-core", "poetry", "pytz", "tzdata", "freezegun", "hypothesis", "PyYAML", "pytest-mock", "parameterized", "attrs", "coverage", "zope.interface",
            "pympler", "cloudpickle", "pexpect")
MESSAGE_TOKENS = 1000  # of one message of the user
MESSAGE_S = 5400  # the longest the agent may work on one message
COMPLETE = "reached the length"
FULL = 0.85  # of the context: an agent refused for length from here on has filled it (Claude Code stops some 23K tokens short)

MOVES = {  # what the user does next: (weight, instruction)
    "extend": (6, "Ask for the next piece of work that builds on what was just done: a related feature, a case it misses, a "
                  "wider version of it."),
    "correct": (4, "Something in what the agent did or said is not how you want it: a name, the interface, the approach, a case "
                   "it handles wrongly. Say what, and ask for it to be changed."),
    "write": (4, "Ask for something substantial to be written from scratch that this work now needs: a new module, a script, "
                 "an example program, a page of documentation, a thorough set of tests."),
    "ask": (4, "Ask a question you want explained in the reply, without changing any code: how some part works, why it was "
               "done this way, what the alternatives and their trade-offs are, what could break."),
    "revise": (2, "Change your mind about something you asked for or agreed to earlier, and say what you want instead."),
}
NEW = {
    "design": (4, "Ask for a written design of a sizeable feature the project does not have, one the subject area below suggests: "
                  "the problem, a few different approaches, what each costs, a decision. In prose, in a new document."),
    "explain": (4, "Ask for a long explanation, in the reply, of a concept or technique of the subject area below, not of this code, "
                   "for a reader who has never met it, with examples the agent makes up."),
    "module": (4, "Ask for a new self-contained module in a new file that needs nothing from the repository, in the subject area "
                  "below: an algorithm, a data structure, a small parser, a tool."),
    "guide": (3, "Ask for a chapter of a guide or an article in a new file, in the subject area below, with a story or "
                 "examples of its own."),
}
COPIED = {
    "rewrite": (5, "Name one existing file and ask for it to be written out again in full with one small mechanical change all through it: "
                   "type annotations on the signatures, sorted functions, another quote style, a renamed variable."),
    "move": (4, "Name some functions, classes or tests, the file they are in and the file they go to (another or a new one). They are to be "
                "written out there in full, unchanged, and taken out of the old file, now, not only planned."),
    "restyle": (3, "Name a test file and ask for it to be written out again in another style (parametrized, plain asserts, fixtures) with "
                   "every name and value kept."),
    "rename": (3, "Pick a function, class or argument of this code and a new name for it, and state both: it is to be changed everywhere, in "
                  "the code, its tests and its documentation, edit by edit."),
    "show": (3, "Ask the agent to put into its reply the complete current text of a file or of some functions, word for word, without comments."),
}
AREAS = tuple(Path(__file__).with_name("subjects.txt").read_text().split("\n")[:-1])  # a new subject for each message of a `new` session
# Left out, Claude Code reads the repository first and a 16K session ends before it has written anything.
STRAIGHT = " Nothing in the repository is needed for it: tell the agent to write straight away from what it knows, without looking around first."
KINDS = {  # the work of a session: what the user is told about it, how it opens, its moves
    "mixed": ("", "Write your first message: put the issue in your own words and ask the agent to fix it, with a test.", MOVES),
    "new": ("\n\nWhat you want in this session is new writing in the agent's own words: designs, explanations, articles and self-contained "
            "new code. The issue is only where your interest started. Every message asks for one long piece on something the session has not "
            "touched yet. You only say what the piece is about and what it should cover: the agent writes it, so give none of the explanation, "
            "outline or answer yourself. Never ask for a fix, an edit, a summary or a repeat of what exists, and tell the agent not to quote existing code "
            "or earlier text." + STRAIGHT,
            "Write your first message: take a subject the issue reminds you of and ask for a written design of a sizeable feature around it "
            "that the project does not have.", NEW),
    "copied": ("\n\nWhat you want in this session is mechanical maintenance; leave the issue alone. Every message says exactly what to change "
               "and in which file, so that nothing has to be designed or decided; you make every choice yourself and never ask the agent for one. All other text stays word for word as it is. The agent "
               "has to write the result out itself with its file tools, not with sed, a script, cp or git mv: say so. One to three files a "
               "message, a few hundred lines each, and other files than last time.",
               "Write your first message: name the file the issue is about and ask for it to be written out again in full with one small "
               "mechanical change all through it, such as type annotations on the signatures.", COPIED),
}
USER = """You are a software developer who works on the open-source project {repo} with a coding agent in a terminal. You \
write the messages to the agent. The agent can read and change the repository and run commands; you see its closing \
message and the list of changed files, not every step.

The work starts from this issue:

{issue}{work}

Write as a busy developer types: direct, specific to this code, one to five sentences, no greeting, no thanks, no \
formatting unless you paste code. The session is one long piece of work that keeps going, so never wrap it up, and do \
not repeat an earlier request. Reply with the message to the agent and nothing else."""


def model_of(url: str) -> str:
    with urllib.request.urlopen(url.rstrip("/") + "/v1/models", timeout=30) as r:
        return json.loads(r.read())["data"][0]["id"]


def spawn(cmd: list[str], cwd: Path, env: dict, timeout: float, stop=lambda: False) -> tuple[int | None, str]:
    """Run to its end, the timeout or `stop()`, then stop everything it started; (exit code, or None when cut off; output)."""
    p = subprocess.Popen(cmd, cwd=cwd, env=env, stdin=subprocess.DEVNULL, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                         text=True, errors="replace", start_new_session=True)
    out, code, end = "", None, time.monotonic() + timeout
    while time.monotonic() < end and not stop():
        try:
            out, code = p.communicate(timeout=min(2, timeout))[0], p.returncode
            break
        except subprocess.TimeoutExpired:
            pass
    try:
        os.killpg(p.pid, signal.SIGKILL)
    except ProcessLookupError:
        pass
    p.wait()
    return code, out


class Project:
    def __init__(self, spec: dict, work: Path, python: Path, claude: Path, box):
        self.box = box
        self.spec, self.name, self.dir = spec, spec["repo"].split("/")[1], work / spec["repo"].split("/")[1]
        self.repo, self.python, self.claude = self.dir / "repo", python, claude

    def env(self, **more: str) -> dict:
        d = self.dir
        who = {f"GIT_{x}_{k}": v for x in ("AUTHOR", "COMMITTER") for k, v in (("NAME", "dev"), ("EMAIL", "dev@example.com"))}
        return {"HOME": f"{d}/home", "TMPDIR": f"{d}/tmp", "CLAUDE_CODE_TMPDIR": f"{d}/tmp", "LANG": "C.UTF-8", "TERM": "dumb",
                "PATH": f"{d}/venv/bin:/usr/local/bin:/usr/bin:/bin", "VIRTUAL_ENV": f"{d}/venv", "GIT_CONFIG_NOSYSTEM": "1", **who, **more}

    def run(self, *cmd: str, port: int | None = None, setup: bool = False, timeout: float = 600,
            stop=lambda: False, **env: str) -> tuple[int | None, str]:
        """In the sandbox. Only the setup, before any agent ran here, has the network."""
        return spawn([*self.box.command(self.dir, [self.claude], self.python, port, setup), *cmd], self.repo, self.env(**env), timeout, stop)

    def prepare(self) -> None:
        """The repository at the issue's commit without what came after, and an environment its tests run in."""
        if (self.dir / "ready").exists():
            return
        shutil.rmtree(self.dir, ignore_errors=True)
        for d in ("home", "tmp"):
            (self.dir / d).mkdir(parents=True)
        git = lambda *a: subprocess.run(["git", *a], cwd=self.repo, check=True, capture_output=True, text=True).stdout  # noqa: E731
        subprocess.run(["git", "clone", "-q", f"https://github.com/{self.spec['repo']}", str(self.repo)], check=True)
        git("checkout", "-q", "--detach", self.spec["commit"])
        git("remote", "remove", "origin")
        for ref in git("for-each-ref", "--format=%(refname)").split():
            git("update-ref", "-d", ref)
        git("checkout", "-q", "-b", "main")
        git("config", "gc.auto", "0")
        shutil.rmtree(self.repo / ".git" / "logs", ignore_errors=True)
        git("reflog", "expire", "--expire=now", "--all")
        git("gc", "-q", "--prune=now")
        none = {"CC": "false", "CXX": "false", "FC": "false", "CARGO": "false"}  # the same environment with and without a compiler
        pip = lambda *a: self.run("python", "-m", "pip", "install", "-q", "--retries", "10", "--timeout", "60", *a,  # noqa: E731
                                  setup=True, timeout=1800, **none)
        installs = self.spec.get("install")  # the dataset's own commands, where it has them
        steps = ([("pytest", "setuptools<81", "wheel"), *map(shlex.split, installs)] if installs
                 else [PACKAGES, ("--no-build-isolation", "-e", ".")])
        for step in (lambda: self.run(str(self.python), "-m", "venv", str(self.dir / "venv"), setup=True),
                     *(lambda args=args: pip(*args) for args in steps)):
            code, out = step()
            if code != 0:
                raise RuntimeError(f"{self.spec['repo']}: {out[-600:]}")
        _, out = self.run("python", "-m", "pytest", "-q", "-x", "--co", timeout=120)
        git("checkout", "-q", ".")
        (self.dir / "ready").write_text((out.strip().splitlines() or ["no output"])[-1] + "\n")


def prepared(project: Project) -> str | None:
    """What went wrong, so that one repository's failure does not hide the next one's."""
    try:
        project.prepare()
    except (RuntimeError, subprocess.CalledProcessError) as e:
        why = f"{e} {getattr(e, 'stderr', None) or ''}".strip()
        return why if project.spec["repo"] in why else f"{project.spec['repo']}: {why}"


def prompts(kind: str) -> dict:
    """Which wording the user had, so that sessions made with different ones do not end up in one set. `mixed` has had one."""
    return {} if kind == "mixed" else {"prompts": hashlib.sha256(repr((USER, AREAS, KINDS[kind])).encode()).hexdigest()[:12]}


def next_message(url: str, model: str, project: Project, seen: list[tuple[str, str]], rng: random.Random,
                 effort: str = "off", room: int = 0, kind: str = "mixed", asks: list[tuple[str, str]] | None = None) -> tuple[str, str]:
    """(move, text): the user's next message after `seen`, its messages so far and what each brought. `effort` "off" turns
    thinking off; another level is sent as reasoning_effort, with `room` tokens for it on top of the message's. `asks`: the (move, subject)
    of each message after the first, where they are dealt beforehand."""
    work, order, moves = KINDS[kind]
    system, move = USER.format(repo=project.spec["repo"], issue=project.spec["issue"], work=work), "open"
    if seen:
        move = rng.choices(list(moves), [w for w, _ in moves.values()])[0]
        if asks:
            move, area = asks[(len(seen) - 1) % len(asks)]
        order = moves[move][1]
        if asks:
            order += f" Subject area: {area}."
        elif kind == "new":  # left to itself the model asks for the same few subjects in every session
            areas = list(AREAS)
            random.Random(project.spec["repo"]).shuffle(areas)
            order += f" Subject area: {areas[(len(seen) - 1) % len(areas)]}."
    msgs = [{"role": "system", "content": system}]
    ask = "The session starts."
    for said, came in seen:
        msgs += [{"role": "user", "content": ask}, {"role": "assistant", "content": said}]
        ask = came
    msgs.append({"role": "user", "content": f"{ask}\n\n[{order}]"})
    return move, say(url, model, msgs, rng, effort, room)


def say(url: str, model: str, msgs: list[dict], rng: random.Random, effort: str, room: int) -> str:
    """What the model playing the user answers, or "" when it cannot in three tries."""
    body = {"model": model, "messages": msgs, "max_tokens": MESSAGE_TOKENS, "temperature": 1.0, "top_p": 0.95}
    if effort == "off":
        body["chat_template_kwargs"] = {"enable_thinking": False}
    else:
        body.update(reasoning_effort=effort, max_tokens=MESSAGE_TOKENS + room)
    for _ in range(3):  # a reply cut at the cap, in its thinking or its text, is no message: draw another
        body["seed"] = rng.getrandbits(31)
        req = urllib.request.Request(url.rstrip("/") + "/v1/chat/completions", json.dumps(body).encode(), {"Content-Type": "application/json"})
        with urllib.request.urlopen(req, timeout=3600) as r:
            choice = json.loads(r.read())["choices"][0]
        text = (choice["message"].get("content") or "").split("</think>")[-1].strip()
        if text and choice.get("finish_reason") != "length":
            return text
    return ""


def filled(size: int, limit: int, said: str) -> bool:
    """Whether what the agent stopped with says that its window, `size` of `limit` tokens in use (used()), has no room left."""
    return size >= FULL * limit and bool(re.search(r"too long|context (length|window)|max_tokens", said))


def complete(session: dict, limit: int, rec: Path) -> bool:
    return session["end"] == COMPLETE or filled(used(rec), limit, session["end"])


def record(project: Project, args, about: dict) -> dict:
    """One session into SET/rec/<name>; what ended it, and a line for each of the user's messages."""
    rec = Path(args.out) / "rec" / project.name
    done, model, user_model = rec / "session.json", about["model"], about["user_model"]
    if done.exists():
        return json.loads(done.read_text())
    if rec.exists():
        raise SystemExit(f"infer-bench: {rec} holds an unfinished recording: move it away to record that session again")
    proxy = agent_traffic.Recorder("127.0.0.1", 0, args.url, rec)  # any free port: other jobs may share the machine
    port = proxy.server_address[1]
    threading.Thread(target=proxy.serve_forever, daemon=True).start()
    env = {"ANTHROPIC_BASE_URL": f"http://127.0.0.1:{port}", "ANTHROPIC_API_KEY": "none", "ANTHROPIC_MODEL": f"{model}[1m]",
           "ANTHROPIC_DEFAULT_HAIKU_MODEL": model, "CLAUDE_CODE_MAX_CONTEXT_TOKENS": str(args.limit),
           "DISABLE_COMPACT": "1", "DISABLE_AUTO_COMPACT": "1", "CLAUDE_CODE_DISABLE_NONESSENTIAL_TRAFFIC": "1", "DISABLE_TELEMETRY": "1",
           "DISABLE_AUTOUPDATER": "1", "API_TIMEOUT_MS": "3600000"}
    rng, seen, log, t0, end = random.Random(f"{args.seed}:{project.spec['instance_id']}:{about.get('try', 0)}"), [], [], time.time(), None
    size, at_most = 0, about.get("target_tokens") if about.get("setting") else None  # a planned length (lengths.py) cuts within a message
    over = lambda: at_most is not None and rec.exists() and last_prompt(rec) > at_most  # noqa: E731
    try:
        while end is None:
            move, said = next_message(args.user_url or args.url, user_model, project, seen, rng, args.user_effort, args.user_thinking_tokens, about["kind"], about.get("asks"))
            if not said:
                end = "the user wrote nothing"
                break
            code, out = project.run(str(project.claude), "-p", said, "--tools", TOOLS, "--dangerously-skip-permissions", "--strict-mcp-config",
                                    "--output-format", "json", *(["--continue"] if seen else []), port=port, timeout=MESSAGE_S, stop=over,
                                    CLAUDE_CODE_MAX_OUTPUT_TOKENS=str(min(32000, (args.limit - size) // 2)), **env)
            try:
                result = json.loads(out.strip().splitlines()[-1])
            except (ValueError, IndexError):
                result = {"is_error": True, "result": out[-500:]}
            _, changed = project.run("sh", "-c", f"git diff --stat {project.spec['commit']} | tail -30; git status --short | grep '^??' | head -20")
            size = last_prompt(rec)
            log.append({"move": move, "said": said, "steps": result.get("num_turns"), "prompt_tokens": size, "seconds": round(time.time() - t0)})
            print(f"{time.strftime('%T')} {project.name}: message {len(log)} ({move}), {result.get('num_turns')} steps, {size} tokens", flush=True)
            closing = str(result.get("result") or "")
            seen.append((said, f"{closing[:6000]}\n\nChanged so far:\n{changed.strip() or 'nothing'}"))
            if over():
                end = COMPLETE
            elif at_most is None and size >= args.tokens or result.get("is_error") and filled(used(rec), args.limit, closing):
                end = COMPLETE
            elif code is None:
                end = f"one message took over {MESSAGE_S} s"
            elif result.get("is_error"):
                end = f"the agent failed: {closing[:300]}"
            elif time.time() - t0 > args.hours * 3600:
                end = f"took over {args.hours} h"
    finally:
        proxy.shutdown()
        proxy.server_close()
    out = {"end": end, "seconds": round(time.time() - t0), "about": about, "messages": log}
    done.write_text(json.dumps(out, indent=1, ensure_ascii=False) + "\n")
    return out


def last_prompt(rec: Path) -> int:
    return max((u["prompt_tokens"] for u in last_usage(rec)), default=0)


def used(rec: Path) -> int:
    """Tokens in the window after the last replies: one long reply can end a session well before its last prompt was full."""
    return max((u["prompt_tokens"] + u["completion_tokens"] for u in last_usage(rec)), default=0)


def last_usage(rec: Path) -> list[dict]:
    return [usage_of(f) for f in sorted(rec.glob("*.resp.gz"))[-4:]]


def usage_of(resp: Path) -> dict:
    try:
        return anthropic.usage(gzip.decompress(resp.read_bytes()))
    except (EOFError, OSError):  # being written: a planned length is watched while the agent works
        return {"prompt_tokens": 0, "completion_tokens": 0}


# ---------------------------------------------------------------- recording -> set

def cleaner():
    """Text without this machine's names. The user's name only as a word of its own, in lower case, as paths have it."""
    home, user, host = str(Path.home()), getpass.getuser(), socket.gethostname()
    pattern = re.compile("|".join([re.escape(home), rf"\b{re.escape(host)}\b", rf"\b{re.escape(user)}\b"]))
    return lambda text: pattern.sub(lambda m: "/home/dev" if m[0] == home else "host" if m[0] == host else "dev", text)


def reply_of(blocks: list[dict]) -> dict:
    """A recorded reply as the chat message it is."""
    of = lambda kind: "".join(b["text"] for b in blocks if b["type"] == kind)  # noqa: E731
    return {"role": "assistant", "content": of("text"), "reasoning_content": of("thinking"),
            "tool_calls": [{"function": {"name": b["name"], "arguments": b["args_text"]}} for b in blocks if b["type"] == "tool_use"]}


def session(rec: Path, spec: dict, tok, at_most: int | None = None) -> dict:
    """The recorded conversation as the set holds it, up to its last prompt of `at_most` tokens."""
    clean, turns = cleaner(), []
    if (rec / "chat.json").exists():
        from evals.infer_bench import lengths
        turns = lengths.turns(rec)
    for line in (rec / "index.jsonl").read_text().splitlines() if not turns else ():
        r = json.loads(line)
        if r.get("status") != 200 or r["path"].split("?")[0] != "/v1/messages":
            continue
        req = json.loads(clean(gzip.decompress((rec / f"{r['seq']:06d}.req.json.gz").read_bytes()).decode()))
        raw = gzip.decompress((rec / f"{r['seq']:06d}.resp.gz").read_bytes())
        usage = anthropic.usage(raw)
        if not req.get("tools") or not usage["completion_tokens"]:
            continue  # a title or a summary on the side, or a request that was given up
        if isinstance(req.get("system"), list):  # Claude Code's billing line is for its own service
            req["system"] = [b for b in req["system"] if not b.get("text", "").startswith("x-anthropic-billing-header")]
        chat = anthropic.to_chat(req, thinking=True)
        reply = reply_of(agent_traffic.messages_response(raw, not raw.lstrip().startswith(b"{"))["blocks"])
        t = {"messages": chat["messages"], "tools": chat["tools"], "reply": reply, "usage": usage, "seconds": round(r["t_end"] - r["t0"], 2),
             "t0": r["t0"], "t_end": r["t_end"]}
        if turns and turns[-1]["messages"] == t["messages"]:
            turns.pop()  # sent again
        turns.append(t)
    if not turns:
        raise SystemExit(f"infer-bench: {rec} holds no turn")
    if at_most:  # the session as it was when its prompt last fitted
        turns = turns[:next((i for i, t in enumerate(turns) if t["usage"]["prompt_tokens"] > at_most), len(turns))]
    messages, rows = turns[-1]["messages"], []
    for i, t in enumerate(turns):
        n = len(t["messages"])
        rows.append({"turn_id": f"{spec['instance_id']}:{i:04d}", "upto": n,
                     **({} if t["messages"] == messages[:n] else {"messages": t["messages"]}),
                     "recorded_prompt_tokens": t["usage"]["prompt_tokens"], "target_output_tokens": t["usage"]["completion_tokens"],
                     "recorded_seconds": t["seconds"]})
        if i + 1 < len(turns):  # a person's pause is not recorded: this user answers at the speed of a machine
            tool = any(m["role"] == "tool" for m in turns[i + 1]["messages"][n:])  # a reminder's text may follow a result
            rows[-1].update(then="tool" if tool else "user", **({"tool_seconds": round(turns[i + 1]["t0"] - t["t_end"], 2)} if tool else {}))
    task = {"task_id": spec["instance_id"], "repo": spec["repo"], "license": spec["license"], "tools": turns[-1]["tools"],
            "messages": messages, "rows": rows}
    said = {r["turn_id"]: copying.reply_text(t["reply"]) for r, t in zip(rows, turns)}
    copying.label(task, tok, lambda row: said[row["turn_id"]])
    return task


def digest(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def shares(rows: list[dict]) -> dict:
    """The rows' copying.label numbers over all their tokens."""
    n = [r["target_output_tokens"] for r in rows]
    said = [a * (1 - r["thinking"]) for a, r in zip(n, rows)]
    mean = lambda key, w: round(sum(a * r[key] for a, r in zip(w, rows)) / max(1, sum(w)), 3)  # noqa: E731
    return {"copied": mean("copied", n), "thinking": mean("thinking", n), "copied_reply": mean("copied_reply", said),
            "copied_earlier": mean("copied_earlier", said)}


def write_set(out: Path, found: list[tuple[dict, dict]], planned: list[dict] | None = None, **about) -> dict:
    """`planned`: what each session was to be (lengths.py), kept with it."""
    tok = copying.tokenizer()
    made = [session(out / "rec" / spec["repo"].split("/")[1], spec, tok, plan.get("target_tokens"))
            for (spec, _), plan in zip(found, planned or [{}] * len(found))]
    for s, plan in zip(made, planned or ()):
        s.update(plan)
    path = out / "sessions.jsonl"
    path.write_text("".join(json.dumps(s, ensure_ascii=False) + "\n" for s in made), encoding="utf-8")
    rows = [r for s in made for r in s["rows"]]
    tokens = sum(r["target_output_tokens"] for r in rows)
    manifest = {"name": "infer-bench sessions", "version": 1, "sha256": digest(path), **about,
                "issues": json.loads(PROJECTS.read_text())["source"], "turns": len(rows), "output_tokens": tokens,
                **shares(rows),
                "sessions": [{"task_id": s["task_id"], **{k: s[k] for k in (planned or [{}])[0]}, "repo": s["repo"], "license": s["license"], "turns": len(s["rows"]),
                              "user_messages": len(s["rows"]) if s.get("setting") == "chat" else len(r["messages"]), "end_tokens": s["rows"][-1]["recorded_prompt_tokens"],
                              "output_tokens": sum(x["target_output_tokens"] for x in s["rows"]), **shares(s["rows"]), "end": r["end"], "seconds": r["seconds"],
                              "rewritten_turns": sum("messages" in x for x in s["rows"])} for s, (_, r) in zip(made, found)]}
    (out / "manifest.json").write_text(json.dumps(manifest, indent=1, ensure_ascii=False) + "\n")
    return manifest


def named(corpus: str) -> tuple[Path, str | None, tuple[int, int] | None]:
    """`traces:SET[@KIND][@LOWk-HIGHk]`: the set, and the kind and lengths (of final prompts, as planned) to take from it."""
    path, *picks = corpus.split(":", 1)[1].split("@")
    kind = band = None
    for pick in picks:
        if pick in KINDS:
            kind = pick
        elif m := re.fullmatch(r"(\d+)k-(\d+)k", pick):
            band = int(m[1]) * 1024, int(m[2]) * 1024
        else:
            raise SystemExit(f"infer-bench: {corpus}: @{pick} is neither a kind ({', '.join(KINDS)}) nor lengths such as @1k-8k")
    return Path(path).expanduser(), kind, band


def picked(corpus: str) -> list[dict]:
    path, kind, band = named(corpus)
    tasks = load(path)
    if (kind or band) and any("target_tokens" not in t for t in tasks):
        raise SystemExit(f"infer-bench: the sessions of {path} have no kind and length of their own (gather --each makes such a set)")
    return [t for t in tasks if (not kind or t["kind"] == kind) and (not band or band[0] <= t["target_tokens"] <= band[1])]


def load(path: Path) -> list[dict]:
    """A set's sessions, as gathered: the file has to be the one its manifest names."""
    manifest = path / "manifest.json"
    if not manifest.exists():
        raise SystemExit(f"infer-bench: {path} is not a session set (infer-bench gather writes one)")
    if digest(path / "sessions.jsonl") != json.loads(manifest.read_text())["sha256"]:
        raise SystemExit(f"infer-bench: {path}/sessions.jsonl is not what its manifest names")
    with open(path / "sessions.jsonl", encoding="utf-8", newline="\n") as f:
        return [json.loads(line) for line in f]


def shard(text: str | None) -> tuple[int, None, int]:
    """`I/N`, I from 0: every Nth task from the Ith on."""
    if not text:
        return 0, None, 1
    try:
        i, n = map(int, text.split("/"))
        assert 0 <= i < n
        return i, None, n
    except (ValueError, AssertionError):
        raise SystemExit(f"infer-bench: --shard {text!r} is not I/N with I from 0 to N-1") from None


def cmd(args) -> int:
    if args.each:
        from evals.infer_bench import lengths
        return lengths.cmd(args)
    out, work = Path(args.out).resolve(), Path(args.work).resolve()
    known = json.loads(PROJECTS.read_text())["projects"]
    if args.projects:
        known = [p for p in known if p["repo"].split("/")[1] in args.projects.split(",")]
    if args.write:
        return finish(out, known, args.sessions, args.limit)
    if not args.python or not (args.url or args.prepare):
        raise SystemExit("infer-bench: gathering needs --python, and --url unless it only prepares")
    claude = shutil.which(args.claude)
    if not claude:
        raise SystemExit("infer-bench: Claude Code is not installed")
    claude = Path(claude).resolve()
    if len(known) < args.sessions:
        raise SystemExit(f"infer-bench: {args.sessions} sessions need as many projects, and there are {len(known)}")
    python = Path(args.python).resolve()
    box = sandbox.choose(args.sandbox, python)
    projects = [Project(p, work, python, claude, box) for p in known[:args.sessions][slice(*shard(args.shard))]]
    if not args.prepare:
        model = model_of(args.url)
        user_model = model_of(args.user_url) if args.user_url else model
        if not next_message(args.user_url or args.url, user_model, projects[0], [], random.Random(0), args.user_effort,
                            args.user_thinking_tokens, args.kind)[1]:
            raise SystemExit(f"infer-bench: {user_model} wrote no opening message as the user in three tries. If it thinks although it is told not "
                             "to, give it --user-effort low and more --user-thinking-tokens")
    work.mkdir(parents=True, exist_ok=True)
    with ThreadPoolExecutor(4) as pool:
        failed = [f for f in pool.map(prepared, projects) if f]
    if failed:
        raise SystemExit(f"infer-bench: {len(failed)} of {len(projects)} repositories cannot be prepared here:\n" + "\n".join(failed))
    for p in projects:
        print(f"{p.name}: {(p.dir / 'ready').read_text().strip()}", flush=True)
    if args.prepare:
        return 0
    (out / "rec").mkdir(parents=True, exist_ok=True)
    about = {"kind": args.kind, **prompts(args.kind), "model": model, "user_model": user_model, "user_effort": args.user_effort,
             "agent": subprocess.run([str(claude), "--version"], capture_output=True, text=True).stdout.strip(), "tools": TOOLS,
             "seed": args.seed, "target_tokens": args.tokens, "engine_version": args.engine_version}
    with ThreadPoolExecutor(args.parallel) as pool:
        ends = list(pool.map(lambda p: record(p, args, about), projects))
    for p, e in zip(projects, ends):
        print(f"{p.name}: {e['end']}", flush=True)
    return 0 if args.shard else finish(out, known, args.sessions, args.limit)


def finish(out: Path, known: list[dict], n: int, limit: int) -> int:
    """Write the set from the first n complete recordings, in the order of projects.json."""
    found, left = [], []
    for spec in known:
        done = out / "rec" / spec["repo"].split("/")[1] / "session.json"
        if done.exists():
            (found if complete(e := json.loads(done.read_text()), limit, done.parent) else left).append((spec, e))
    if left:
        print("left out: " + "; ".join(f"{s['repo']} ({e['end']})" for s, e in left))
    if not found:
        raise SystemExit(f"infer-bench: {out}/rec holds no complete session")
    found = found[:n]
    abouts = [{"kind": "mixed", **(e.get("about") or {})} for _, e in found]  # recordings from before there were kinds
    if any(a != abouts[0] for a in abouts):
        raise SystemExit("infer-bench: the sessions were not all recorded the same way (their session.json differ in `about`)")
    m = write_set(out, found, **abouts[0])
    print(json.dumps({k: m[k] for k in ("turns", "output_tokens", "kind", "copied", "thinking", "copied_reply")}))
    for s in m["sessions"]:
        print(f"{s['repo']:<28} {s['turns']:>4} turns {s['user_messages']:>3} messages {s['end_tokens']:>7} tokens  {s['copied']:.0%} copied  {s['end']}")
    return 0


def add_parser(sub) -> None:
    p = sub.add_parser("gather", help="make a set of long coding sessions with a model, for --corpus traces:SET")
    p.add_argument("--url", help="the server the agent works with (Anthropic Messages)")
    p.add_argument("--out", required=True, help="the set's directory")
    p.add_argument("--sessions", type=int, default=8)
    p.add_argument("--each", type=int, metavar="N", help="instead of --sessions, --tokens and --kind: N sessions ending at each of 1K, 2K, 4K ... "
                   "128K tokens, the three kinds in equal parts (lengths.py)")
    p.add_argument("--first", type=int, metavar="M", help="with --each: only the plan's first M sessions; 24 are one of each length and kind")
    p.add_argument("--chat-effort", help="with --each: the reasoning_effort of the replies in its chats (default: the server's)")
    p.add_argument("--kind", choices=tuple(KINDS), default="mixed", help="the work asked for: new writing, a developer's mixed day (default), or "
                   "mechanical changes that keep the text; one --out a kind")
    p.add_argument("--parallel", type=int, default=4, help="sessions at a time (default %(default)s)")
    p.add_argument("--projects", help="only these repositories of projects.json, by name, comma-separated")
    p.add_argument("--tokens", type=int, default=235_000, help="a session ends once a prompt is this long (default %(default)s)")
    p.add_argument("--limit", type=int, default=262_144, help="the server's context length (default %(default)s)")
    p.add_argument("--hours", type=float, default=6, help="a session gets no new message after this (default %(default)s)")
    p.add_argument("--user-url", help="another server to play the user (OpenAI chat completions)")
    p.add_argument("--user-effort", default="off", help="the user's thinking: off (default), or a reasoning_effort for a model that cannot "
                   "turn it off")
    p.add_argument("--user-thinking-tokens", type=int, default=8000, help="room for that thinking, on top of a message's (default %(default)s)")
    p.add_argument("--shard", metavar="I/N", help="record only every Nth task from the Ith (from 0): several machines, one --out; then --write")
    p.add_argument("--write", action="store_true", help="only write the set, from the first --sessions complete recordings in --out")
    p.add_argument("--work", default="/var/tmp/infer-bench-gather", help="repositories and environments; prompts show this path")
    p.add_argument("--python", help="the interpreter for the repositories, 3.10 for projects.json's")
    p.add_argument("--sandbox", choices=("auto", *sandbox.KINDS), default="auto", help="auto: Landlock, or bubblewrap on a kernel without it")
    p.add_argument("--claude", default="claude", help="Claude Code's command")
    p.add_argument("--engine-version", help="what serves the model, for the manifest")
    p.add_argument("--seed", type=int, default=0, help="another order of the user's moves")
    p.add_argument("--prepare", action="store_true", help="only clone and install the repositories")
    p.set_defaults(fn=cmd)
