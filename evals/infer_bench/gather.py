"""Make a set of long coding sessions for a model: Claude Code at work on real repositories, the model playing its user.

    sharar-eval infer-bench gather --url URL --out SET [--sessions 8] [--parallel 4] [--tokens 245000]
    sharar-eval infer-bench run --url URL --corpus traces:SET --dispatch agents:1/24,agents:4/10 ...

A session is one evolving piece of work in one repository of projects.json, started from a real issue. The user is a
second conversation with the same model (or --user-url's) that sees what a person at the terminal would: its own
messages, the agent's closing message and which files changed. It writes the opening request and every later one,
after what just happened; what kind of message comes next (MOVES) is drawn from a seeded list, so that sessions also ask for new text
and explanations instead of drifting into one habit. Its replies are not part of the recording. The session ends when a
prompt reaches --tokens; nothing is compacted on the way.

The agent runs in jail.py: it writes only to its session's directory, reads the system and that directory, and connects
only to its recording proxy. Commits after the issue's are cut from the repository's history, so the fix is not there
to be found. `prepare` (clone, virtual environment, the project's own dependencies) needs the network, the session not.

The set (`SET/sessions.jsonl`, `manifest.json`) holds each conversation once with a row a turn: the messages it had, the
tokens of the reply, and how much of the reply copies its context (copying.py), the level a run reports it under. The
history keeps the model's thinking, as the agent sent it back. The home directory, user and host names of the
machine are replaced. The raw recordings stay in SET/rec; a session that is there is not recorded again.
"""
from __future__ import annotations

import getpass
import gzip
import hashlib
import json
import os
import random
import re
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
from evals.infer_bench import anthropic, copying, jail

PROJECTS = Path(__file__).with_name("projects.json")
TOOLS = "Bash,Read,Edit,Write,Glob,Grep,TodoWrite"
# What the repositories' tests and build backends import; a commit's own metadata seldom lists it.
PACKAGES = ("pytest<8", "setuptools<66", "wheel", "setuptools_scm<8", "hatchling", "hatch-vcs", "hatch-fancy-pypi-readme", "flit_core",
            "poetry-core", "poetry", "pytz", "tzdata", "freezegun", "hypothesis", "PyYAML", "pytest-mock", "parameterized", "attrs", "coverage", "zope.interface",
            "pympler", "cloudpickle", "pexpect")
MESSAGE_S = 5400  # the longest the agent may work on one message
PORT = 31500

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
USER = """You are a software developer who works on the open-source project {repo} with a coding agent in a terminal. You \
write the messages to the agent. The agent can read and change the repository and run commands; you see its closing \
message and the list of changed files, not every step.

The work starts from this issue:

{issue}

Write as a busy developer types: direct, specific to this code, one to five sentences, no greeting, no thanks, no \
formatting unless you paste code. The session is one long piece of work that keeps going, so never wrap it up, and do \
not repeat an earlier request. Reply with the message to the agent and nothing else."""


def model_of(url: str) -> str:
    with urllib.request.urlopen(url.rstrip("/") + "/v1/models", timeout=30) as r:
        return json.loads(r.read())["data"][0]["id"]


def spawn(cmd: list[str], cwd: Path, env: dict, timeout: float) -> tuple[int | None, str]:
    """Run to its end or the timeout, then stop everything it started; (exit code, or None at the timeout; output)."""
    p = subprocess.Popen(cmd, cwd=cwd, env=env, stdin=subprocess.DEVNULL, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                         text=True, errors="replace", start_new_session=True)
    try:
        out, code = p.communicate(timeout=timeout)[0], p.returncode
    except subprocess.TimeoutExpired:
        out, code = "", None
    try:
        os.killpg(p.pid, signal.SIGKILL)
    except ProcessLookupError:
        pass
    p.wait()
    return code, out


class Project:
    def __init__(self, spec: dict, work: Path, python: Path, claude: Path):
        self.spec, self.name, self.dir = spec, spec["repo"].split("/")[1], work / spec["repo"].split("/")[1]
        self.repo, self.python, self.claude = self.dir / "repo", python, claude

    def env(self, **more: str) -> dict:
        d = self.dir
        who = {f"GIT_{x}_{k}": v for x in ("AUTHOR", "COMMITTER") for k, v in (("NAME", "dev"), ("EMAIL", "dev@example.com"))}
        return {"HOME": f"{d}/home", "TMPDIR": f"{d}/tmp", "CLAUDE_CODE_TMPDIR": f"{d}/tmp", "LANG": "C.UTF-8", "TERM": "dumb",
                "PATH": f"{d}/venv/bin:/usr/local/bin:/usr/bin:/bin", "VIRTUAL_ENV": f"{d}/venv", "GIT_CONFIG_NOSYSTEM": "1", **who, **more}

    def run(self, *cmd: str, port: int | None = None, setup: bool = False, timeout: float = 600, **env: str) -> tuple[int | None, str]:
        """In the jail. Only the setup, before any agent ran here, resolves names and reaches the network (HTTPS)."""
        ro = [self.python.parents[1], self.claude, *(["/run/systemd/resolve"] if setup else [])]
        ports = [443] if setup else [port] if port else []
        return spawn([*jail.command([self.dir], ro, ports), *cmd], self.repo, self.env(**env), timeout)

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
        pip = lambda *a: self.run("python", "-m", "pip", "install", "-q", "--retries", "10", "--timeout", "60", *a, setup=True, timeout=1800)  # noqa: E731
        for step in (lambda: self.run(str(self.python), "-m", "venv", str(self.dir / "venv"), setup=True), lambda: pip(*PACKAGES),
                     lambda: pip("--no-build-isolation", "-e", ".")):
            code, out = step()
            if code != 0:
                raise RuntimeError(f"{self.spec['repo']}: {out[-600:]}")
        _, out = self.run("python", "-m", "pytest", "-q", "-x", "--co", timeout=120)
        git("checkout", "-q", ".")
        (self.dir / "ready").write_text((out.strip().splitlines() or ["no output"])[-1] + "\n")


def next_message(url: str, model: str, project: Project, seen: list[tuple[str, str]], rng: random.Random) -> tuple[str, str]:
    """(move, text): the user's next message after `seen`, its messages so far and what each brought."""
    system = USER.format(repo=project.spec["repo"], issue=project.spec["issue"])
    if seen:
        move = rng.choices(list(MOVES), [w for w, _ in MOVES.values()])[0]
        order = MOVES[move][1]
    else:
        move, order = "open", "Write your first message: put the issue in your own words and ask the agent to fix it, with a test."
    msgs = [{"role": "system", "content": system}]
    ask = "The session starts."
    for said, came in seen:
        msgs += [{"role": "user", "content": ask}, {"role": "assistant", "content": said}]
        ask = came
    msgs.append({"role": "user", "content": f"{ask}\n\n[{order}]"})
    body = {"model": model, "messages": msgs, "max_tokens": 1000, "temperature": 1.0, "top_p": 0.95, "seed": rng.getrandbits(31),
            "chat_template_kwargs": {"enable_thinking": False}}
    req = urllib.request.Request(url.rstrip("/") + "/v1/chat/completions", json.dumps(body).encode(), {"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=3600) as r:
        text = json.loads(r.read())["choices"][0]["message"]["content"] or ""
    return move, text.split("</think>")[-1].strip()


def record(project: Project, args, port: int, model: str, user_model: str) -> dict:
    """One session into SET/rec/<name>; what ended it, and a line for each of the user's messages."""
    rec = Path(args.out) / "rec" / project.name
    done = rec / "session.json"
    if done.exists():
        return json.loads(done.read_text())
    if rec.exists():
        raise SystemExit(f"infer-bench: {rec} holds an unfinished recording: move it away to record that session again")
    proxy = agent_traffic.Recorder("127.0.0.1", port, args.url, rec)
    threading.Thread(target=proxy.serve_forever, daemon=True).start()
    env = {"ANTHROPIC_BASE_URL": f"http://127.0.0.1:{port}", "ANTHROPIC_API_KEY": "none", "ANTHROPIC_MODEL": f"{model}[1m]",
           "ANTHROPIC_DEFAULT_HAIKU_MODEL": model, "CLAUDE_CODE_MAX_CONTEXT_TOKENS": str(args.limit), "CLAUDE_CODE_MAX_OUTPUT_TOKENS": "32000",
           "DISABLE_COMPACT": "1", "DISABLE_AUTO_COMPACT": "1", "CLAUDE_CODE_DISABLE_NONESSENTIAL_TRAFFIC": "1", "DISABLE_TELEMETRY": "1",
           "DISABLE_AUTOUPDATER": "1", "API_TIMEOUT_MS": "3600000"}
    rng, seen, log, t0, end = random.Random(f"{args.seed}:{project.spec['instance_id']}"), [], [], time.time(), None
    try:
        while end is None:
            move, said = next_message(args.user_url or args.url, user_model, project, seen, rng)
            if not said:
                end = "the user wrote nothing"
                break
            code, out = project.run(str(project.claude), "-p", said, "--tools", TOOLS, "--dangerously-skip-permissions", "--strict-mcp-config",
                                    "--output-format", "json", *(["--continue"] if seen else []), port=port, timeout=MESSAGE_S, **env)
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
            if size >= args.tokens:
                end = "reached the length"
            elif code is None:
                end = f"one message took over {MESSAGE_S} s"
            elif result.get("is_error"):
                end = f"the agent failed: {closing[:300]}"
            elif time.time() - t0 > args.hours * 3600:
                end = f"took over {args.hours} h"
    finally:
        proxy.shutdown()
        proxy.server_close()
    out = {"end": end, "seconds": round(time.time() - t0), "messages": log}
    done.write_text(json.dumps(out, indent=1, ensure_ascii=False) + "\n")
    return out


def last_prompt(rec: Path) -> int:
    return max((anthropic.usage(gzip.decompress(f.read_bytes()))["prompt_tokens"] for f in sorted(rec.glob("*.resp.gz"))[-4:]), default=0)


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


def session(rec: Path, spec: dict, tok) -> dict:
    """The recorded conversation as the set holds it."""
    clean, turns = cleaner(), []
    for line in (rec / "index.jsonl").read_text().splitlines():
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
        t = {"messages": chat["messages"], "tools": chat["tools"], "reply": reply, "usage": usage, "seconds": round(r["t_end"] - r["t0"], 2)}
        if turns and turns[-1]["messages"] == t["messages"]:
            turns.pop()  # sent again
        turns.append(t)
    if not turns:
        raise SystemExit(f"infer-bench: {rec} holds no turn")
    messages, rows = turns[-1]["messages"], []
    for i, t in enumerate(turns):
        n = len(t["messages"])
        rows.append({"turn_id": f"{spec['instance_id']}:{i:04d}", "upto": n,
                     **({} if t["messages"] == messages[:n] else {"messages": t["messages"]}),
                     "recorded_prompt_tokens": t["usage"]["prompt_tokens"], "target_output_tokens": t["usage"]["completion_tokens"],
                     "recorded_seconds": t["seconds"]})
    task = {"task_id": spec["instance_id"], "repo": spec["repo"], "license": spec["license"], "tools": turns[-1]["tools"],
            "messages": messages, "rows": rows}
    said = {r["turn_id"]: copying.reply_text(t["reply"]) for r, t in zip(rows, turns)}
    copying.label(task, tok, lambda row: said[row["turn_id"]])
    return task


def digest(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def write_set(out: Path, found: list[tuple[dict, dict]], **about) -> dict:
    tok = copying.tokenizer()
    made = [session(out / "rec" / spec["repo"].split("/")[1], spec, tok) for spec, _ in found]
    path = out / "sessions.jsonl"
    path.write_text("".join(json.dumps(s, ensure_ascii=False) + "\n" for s in made), encoding="utf-8")
    rows = [r for s in made for r in s["rows"]]
    tokens = sum(r["target_output_tokens"] for r in rows)
    manifest = {"name": "infer-bench sessions", "version": 1, "sha256": digest(path), **about,
                "issues": json.loads(PROJECTS.read_text())["source"], "turns": len(rows), "output_tokens": tokens,
                "levels": {n: {"turns": sum(r["level"] == n for r in rows),
                               "tokens": round(sum(r["target_output_tokens"] for r in rows if r["level"] == n) / tokens, 3)} for n, _ in copying.LEVELS},
                "sessions": [{"task_id": s["task_id"], "repo": s["repo"], "license": s["license"], "turns": len(s["rows"]),
                              "user_messages": len(r["messages"]), "end_tokens": s["rows"][-1]["recorded_prompt_tokens"],
                              "output_tokens": sum(x["target_output_tokens"] for x in s["rows"]), "end": r["end"], "seconds": r["seconds"],
                              "rewritten_turns": sum("messages" in x for x in s["rows"])} for s, (_, r) in zip(made, found)]}
    (out / "manifest.json").write_text(json.dumps(manifest, indent=1, ensure_ascii=False) + "\n")
    return manifest


def load(path: Path) -> list[dict]:
    """A set's sessions, as gathered: the file has to be the one its manifest names."""
    manifest = path / "manifest.json"
    if not manifest.exists():
        raise SystemExit(f"infer-bench: {path} is not a session set (infer-bench gather writes one)")
    if digest(path / "sessions.jsonl") != json.loads(manifest.read_text())["sha256"]:
        raise SystemExit(f"infer-bench: {path}/sessions.jsonl is not what its manifest names")
    with open(path / "sessions.jsonl", encoding="utf-8", newline="\n") as f:
        return [json.loads(line) for line in f]


def cmd(args) -> int:
    out, work = Path(args.out).resolve(), Path(args.work).resolve()
    if jail.abi() < 6:
        raise SystemExit("infer-bench: gathering runs an agent's commands and needs Landlock with network rules (Linux 6.12)")
    claude = shutil.which(args.claude)
    if not claude:
        raise SystemExit("infer-bench: Claude Code is not installed")
    claude = Path(claude).resolve()
    known = json.loads(PROJECTS.read_text())["projects"]
    if args.projects:
        known = [p for p in known if p["repo"].split("/")[1] in args.projects.split(",")]
    if len(known) < args.sessions:
        raise SystemExit(f"infer-bench: {args.sessions} sessions need as many projects, and there are {len(known)}")
    projects = [Project(p, work, Path(args.python).resolve(), claude) for p in known[:args.sessions]]
    work.mkdir(parents=True, exist_ok=True)
    with ThreadPoolExecutor(4) as pool:
        list(pool.map(Project.prepare, projects))
    for p in projects:
        print(f"{p.name}: {(p.dir / 'ready').read_text().strip()}", flush=True)
    if args.prepare:
        return 0
    (out / "rec").mkdir(parents=True, exist_ok=True)
    model = model_of(args.url)
    user_model = model_of(args.user_url) if args.user_url else model
    with ThreadPoolExecutor(args.parallel) as pool:
        ends = list(pool.map(lambda x: record(x[1], args, PORT + x[0], model, user_model), enumerate(projects)))
    version = subprocess.run([str(claude), "--version"], capture_output=True, text=True).stdout.strip()
    m = write_set(out, [(p.spec, e) for p, e in zip(projects, ends)], model=model, user_model=user_model, agent=version, tools=TOOLS,
                  seed=args.seed, target_tokens=args.tokens, engine_version=args.engine_version)
    print(json.dumps({k: m[k] for k in ("turns", "output_tokens", "levels")}))
    for s in m["sessions"]:
        print(f"{s['repo']:<28} {s['turns']:>4} turns {s['user_messages']:>3} messages {s['end_tokens']:>7} tokens  {s['end']}")
    return 0


def add_parser(sub) -> None:
    p = sub.add_parser("gather", help="make a set of long coding sessions with a model, for --corpus traces:SET")
    p.add_argument("--url", required=True, help="the server the agent works with (Anthropic Messages)")
    p.add_argument("--out", required=True, help="the set's directory")
    p.add_argument("--sessions", type=int, default=8)
    p.add_argument("--parallel", type=int, default=4, help="sessions at a time (default %(default)s)")
    p.add_argument("--projects", help="only these repositories of projects.json, by name, comma-separated")
    p.add_argument("--tokens", type=int, default=245_000, help="a session ends once a prompt is this long (default %(default)s)")
    p.add_argument("--limit", type=int, default=262_144, help="the server's context length (default %(default)s)")
    p.add_argument("--hours", type=float, default=6, help="a session gets no new message after this (default %(default)s)")
    p.add_argument("--user-url", help="another server to play the user (OpenAI chat completions)")
    p.add_argument("--work", default="/var/tmp/infer-bench-gather", help="repositories and environments; prompts show this path")
    p.add_argument("--python", required=True, help="the interpreter for the repositories, 3.10 for projects.json's")
    p.add_argument("--claude", default="claude", help="Claude Code's command")
    p.add_argument("--engine-version", help="what serves the model, for the manifest")
    p.add_argument("--seed", type=int, default=0, help="another order of the user's moves")
    p.add_argument("--prepare", action="store_true", help="only clone and install the repositories")
    p.set_defaults(fn=cmd)
