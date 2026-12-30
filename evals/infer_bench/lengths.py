"""The plan of a set, and its chats. `gather --each N` records N sessions that end at each of 1K, 2K, 4K ... 128K tokens,
the three kinds of work in equal parts.

A session is recorded at its own length, not cut from a longer one: it stops at the first prompt that does not fit, and keeps the
turns before it. Claude Code's own prompt and tools take 5.2K to 5.5K tokens, so it cannot make the short ones. They are
plain chats: a developer and an assistant without tools, code of a real repository pasted into the messages. 16K has both,
so that what changes with the length can be told from what changes with the setting.

| Final prompt | Setting |
|---|---|
| 1K, 2K, 4K, 8K | chat |
| 16K | half chat, half Claude Code |
| 32K, 64K, 128K | Claude Code |

A chat differs from the agent in more than its length: no tool calls, almost no fixed prompt, and the thinking of earlier
replies is not sent back, as chat windows do it (Claude Code sends it back).

Every session has a repository and an issue of its own (projects.json, whose tests run, for the agent's mixed work;
more_projects.json for the others), and no two `new` sessions are asked for the same thing: each message after the
first has its own pair of a form (design, explanation, module, guide) and a subject of subjects.txt.

The plan depends on N alone. Its first 24 sessions are one of each length and kind. --shard I/M records every Mth of them, the
long ones first; a job that is started again goes on with what is missing, and --write makes the set from what all jobs left in --out.
"""
from __future__ import annotations

import hashlib
import json
import random
import re
import shutil
import subprocess
import time
import urllib.request
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from evals.infer_bench import gather, sandbox
from evals.infer_bench.spec import KINDS

MORE = Path(__file__).with_name("more_projects.json")
TOKENS = tuple(1024 << i for i in range(8))
MESSAGES = {1024: 4, 2048: 5, 4096: 6, 8192: 8, 16384: 10}  # of the user in a chat, about
ASKS = {"chat": {1024: 6, 2048: 8, 4096: 9, 8192: 12, 16384: 15}, "agent": {16384: 6, 32768: 10, 65536: 18, 131072: 34}}  # subjects dealt to a `new` session
TRIES = 3
SHORT = 0.7  # of its length: a last fitting prompt below this is nearer to the next shorter length, and the session is recorded again
REPLY_TOKENS = 16_384  # thinking included
SYSTEM = "You are a coding assistant in a chat window."
SIZE = " An answer has room for about {words} words, code included: ask for something of that size."
BRIEF = " Keep an answer, code included, to about {words} words."  # not for `copied`: the code it is given sets the length
USER = """You are a software developer who works on the open-source project {repo} and asks a coding assistant for help in a chat window. \
You write the messages to the assistant. It has no access to the project: it knows only what is in the chat.

You have this issue in mind:

{issue}{work}

Write as a busy developer types: direct, specific, one to three sentences, no greeting, no thanks, no formatting. Do not paste \
code yourself: where a message comes with code, it is put under your text. The chat keeps going, so never wrap it up, and do not repeat \
an earlier request.{size} Reply with the message to the assistant and nothing else."""
CHAT = {  # as gather.KINDS: what the user is told, how it opens, its moves; `code` marks those that come with code pasted under them
    "new": (gather.KINDS["new"][0].removesuffix(gather.STRAIGHT).replace("the agent", "the assistant") + " Everything is written in the reply; there are no files.",
            gather.KINDS["new"][1], gather.NEW),
    "mixed": ("", "Write your first message: put the problem in your own words and ask for a fix. The code below goes under your message.",
              {**gather.MOVES, "code": (5, "Turn to the code below, which goes under your message: say what you want changed, added or explained in it.")}),
    "copied": ("\n\nWhat you want in this chat is mechanical maintenance; leave the issue alone. Every message says exactly what to change, so that nothing "
               "has to be designed or decided. All other text stays word for word as it is, and the assistant writes the whole code out again, "
               "with nothing left out: say so.",
               "Write your first message: ask for the code below, which goes under your message, to be written out again in full with one small mechanical "
               "change all through it, such as type annotations on the signatures.",
               {"code": (5, "Ask for the code below, which goes under your message, to be written out again in full with one small mechanical change all through "
                            "it: type annotations, another quote style, sorted functions, a renamed variable. Another change than last time."),
                "rename": (2, "Pick a name in the code the assistant wrote last and a new name for it, state both, and ask for that code to be written out again in "
                              "full with it.")}),
}


def plan(each: int) -> list[dict]:
    """The sessions in order: a row holds each length once, three rows each length with each kind."""
    ready = iter(json.loads(gather.PROJECTS.read_text())["projects"])
    more = json.loads(MORE.read_text())["projects"]
    pasted, plain = iter([p for p in more if "path" in p]), iter([p for p in more if "path" not in p])
    slots = []
    for row in range(each):
        for i, tokens in enumerate(TOKENS):
            k = (row + i) % 3
            setting = "chat" if tokens < 16384 or tokens == 16384 and (row // 3 + k) % 2 else "agent"
            slots.append({"kind": KINDS[k], "setting": setting, "target_tokens": tokens})
    for s in slots:  # the agent's `new` and `copied` work needs no tests to run, and no code to paste
        first = ready if s["setting"] == "agent" and s["kind"] == "mixed" else pasted if s["setting"] == "chat" else plain
        s["project"] = next(first, None) or (next(pasted, None) if first is plain else None)
        if s["project"] is None:
            raise SystemExit(f"infer-bench: --each {each} needs more repositories than projects.json and more_projects.json have")
    forms, areas, deck = list(gather.NEW), list(gather.AREAS), []
    random.Random("subjects").shuffle(areas)
    for turn in range(len(forms)):
        deck += [(forms[(i + turn) % len(forms)], a) for i, a in enumerate(areas)]
    for s in slots:
        if s["kind"] == "new":
            n = ASKS[s["setting"]][s["target_tokens"]]
            s["asks"], deck = deck[:n], deck[n:]
            if len(s["asks"]) < n:
                raise SystemExit(f"infer-bench: --each {each} needs more subjects than subjects.txt has")
    return slots


def pieces(text: str, chars: int, line: int) -> list[str]:
    """The file as parts of about `chars` to paste, cut where a function or class starts, from the part that holds `line` on."""
    blocks, at = [], 0
    for n, row in enumerate(text.splitlines(keepends=True), 1):
        if not blocks or re.match(r"(    )?(@|def |class |async def )", row) and not blocks[-1].rstrip().rsplit("\n", 1)[-1].lstrip().startswith("@"):
            blocks.append("")
        blocks[-1] += row
        if n == line:
            at = len(blocks) - 1
    out = []
    for i, block in enumerate(blocks[at:] + blocks[:at]):
        if out and i != len(blocks) - at and len(out[-1]) + len(block) <= 1.2 * chars:
            out[-1] += block
        else:
            out.append(block)
    out = [cut(b, round(1.5 * chars)) for b in out]
    return [b.strip("\n") for b in out if len(b) >= 0.4 * chars] or [out[0].strip("\n")]


def cut(block: str, chars: int) -> str:
    """Whole lines of a block, up to about `chars`."""
    return block if len(block) <= chars else block[:chars].rsplit("\n", 1)[0] + "\n"


def source(project: gather.Project) -> str:
    """The file a chat pastes from, at the issue's commit; only that commit is fetched."""
    path = project.dir / "source.py"
    if not path.exists():
        shutil.rmtree(project.dir, ignore_errors=True)
        project.repo.mkdir(parents=True)
        for cmd in (("init", "-q"), ("fetch", "-q", "--depth", "1", f"https://github.com/{project.spec['repo']}", project.spec["commit"])):
            subprocess.run(["git", *cmd], cwd=project.repo, check=True, capture_output=True, text=True)
        text = subprocess.run(["git", "show", f"FETCH_HEAD:{project.spec['path']}"], cwd=project.repo, check=True, capture_output=True).stdout
        path.write_bytes(text)
    return path.read_text(encoding="utf-8")


def answer(url: str, model: str, messages: list[dict], effort: str | None, seed: int) -> dict:
    body = {"model": model, "messages": messages, "max_tokens": REPLY_TOKENS, "seed": seed, **({"reasoning_effort": effort} if effort else {})}
    req = urllib.request.Request(url.rstrip("/") + "/v1/chat/completions", json.dumps(body).encode(), {"Content-Type": "application/json"})
    t0 = time.time()
    with urllib.request.urlopen(req, timeout=3600) as r:
        out = json.loads(r.read())
    choice, m = out["choices"][0], out["choices"][0]["message"]
    thought, _, text = (m.get("content") or "").rpartition("</think>")
    return {"reply": {"role": "assistant", "content": text.strip(), "reasoning_content": m.get("reasoning_content") or m.get("reasoning") or thought},
            "usage": {k: out["usage"][k] for k in ("prompt_tokens", "completion_tokens")}, "finish": choice.get("finish_reason"), "seconds": round(time.time() - t0, 2)}


def chat(project: gather.Project, args, about: dict) -> dict:
    """One chat into SET/rec/<name>, as gather.record does for the agent."""
    rec, tokens, kind = Path(args.out) / "rec" / project.name, about["target_tokens"], about["kind"]
    work, opening, moves = CHAT[kind]
    each = tokens / MESSAGES[tokens]  # tokens an exchange may add
    size = {"new": 0, "mixed": tokens / 8, "copied": (each - 60) / 2}[kind] * 3.5  # characters to paste at a time
    code = pieces(source(project), round(size), project.spec["line"]) if size else []
    rng = random.Random(f"{about['seed']}:{project.spec['instance_id']}:{about['try']}")
    words = max(40, round((each - 80 - (tokens / 16 if kind == "mixed" else 0)) * 0.6 / 10) * 10)
    history = [{"role": "system", "content": SYSTEM + (BRIEF.format(words=words) if kind != "copied" else "")}]
    asked = [{"role": "system", "content": USER.format(repo=project.spec["repo"], issue=project.spec["issue"], work=work,
                                                        size=SIZE.format(words=words) if kind != "copied" else "")}]
    turns, log, t0, end, came = [], [], time.time(), None, "The chat starts."
    rec.mkdir(parents=True)
    while end is None:
        n = len(log)
        move, order = "open", opening
        if n and kind == "new":
            move, area = about["asks"][(n - 1) % len(about["asks"])]
            order = f"{moves[move][1]} Subject area: {area}."
        elif n:
            left = {m: w for m, (w, _) in moves.items() if m != "code" or code}
            move = rng.choices(list(left), list(left.values()))[0]
            order = moves[move][1]
        paste = f"\n\n```python\n{code.pop(0)}\n```" if kind != "new" and move in ("open", "code") else ""
        asked.append({"role": "user", "content": f"{came}\n\n[{order}]{paste}"})
        said = gather.say(args.user_url or args.url, about["user_model"], asked, rng, args.user_effort, args.user_thinking_tokens)
        said = said.split("```")[0].strip()
        if not said:
            end = "the user wrote nothing"
            break
        history.append({"role": "user", "content": said + paste})
        got = answer(args.url, about["model"], history, args.chat_effort, rng.getrandbits(31))
        log.append({"move": move, "said": said, "prompt_tokens": got["usage"]["prompt_tokens"], "seconds": round(time.time() - t0)})
        if got["usage"]["prompt_tokens"] > tokens:
            end = gather.COMPLETE
        elif got["finish"] == "length" or not got["reply"]["content"]:
            end = "a reply ran to its cap" if got["finish"] == "length" else "a reply was empty"
        elif n >= 4 * MESSAGES[tokens]:
            end = f"still at {got['usage']['prompt_tokens']} tokens after {n + 1} messages"
        else:
            turns.append({"upto": len(history), **got})
            came = got["reply"]["content"]
            history.append({"role": "assistant", "content": came})
            asked.append({"role": "assistant", "content": said})  # without the code: shown its own pastes, the user starts to paste too
    (rec / "chat.json").write_text(json.dumps({"messages": history, "turns": turns}, indent=1, ensure_ascii=False) + "\n")
    out = {"end": end, "seconds": round(time.time() - t0), "about": about, "messages": log}
    (rec / "session.json").write_text(json.dumps(out, indent=1, ensure_ascii=False) + "\n")
    return out


def turns(rec: Path) -> list[dict]:
    """A recorded chat as gather.session reads an agent's traffic."""
    d = json.loads((rec / "chat.json").read_text())
    return [{"messages": d["messages"][:t["upto"]], "tools": [], "reply": t["reply"], "usage": t["usage"], "seconds": t["seconds"]} for t in d["turns"]]


def prompts(rec: Path) -> list[int]:
    if (rec / "chat.json").exists():
        return [t["usage"]["prompt_tokens"] for t in turns(rec)]
    return [u["prompt_tokens"] for f in sorted(rec.glob("*.resp.gz")) if (u := gather.usage_of(f))["completion_tokens"]]


def short(rec: Path, tokens: int, kind: str) -> str | None:
    """Why the recording is no session of its length: it stops well before, or before the first thing asked for is done. A `mixed`
    session may stop within its fix (Claude Code's take 20K tokens and more): reading and editing are that work already."""
    fit = [p for p in prompts(rec) if p <= tokens]
    if max(fit, default=0) < SHORT * tokens or len(fit) < 2:
        return f"{len(fit)} turns fit in {tokens} tokens, the last at {max(fit, default=0)}"
    if kind != "mixed" and json.loads((rec / "session.json").read_text())["messages"][0]["prompt_tokens"] > tokens:
        return f"nothing asked for was done within {tokens} tokens"


def done(rec: Path) -> dict | None:
    """The finished recording, when it is a session of its length."""
    if not (rec / "session.json").exists():
        return None
    s = json.loads((rec / "session.json").read_text())
    return s if s["end"] == gather.COMPLETE and not short(rec, s["about"]["target_tokens"], s["about"]["kind"]) else None


def one(slot: dict, project: gather.Project, args, common: dict) -> str | None:
    """Record a session of the plan unless it is there, in up to TRIES tries; what went wrong. Failed tries are kept in SET/failed."""
    rec, why = Path(args.out) / "rec" / project.name, None
    if done(rec):
        return None
    before = len(list((Path(args.out) / "failed").glob(f"{project.name}.*")))  # a job that is started again draws anew
    for i in range(before, before + TRIES):
        if rec.exists():  # a failed try, or a job that was stopped
            aside = Path(args.out) / "failed"
            aside.mkdir(exist_ok=True)
            rec.rename(aside / f"{project.name}.{time.time_ns()}")
            if slot["setting"] == "agent":
                shutil.rmtree(project.dir, ignore_errors=True)
        try:
            about = {**common, **{k: v for k, v in slot.items() if k != "project"}, "try": i}
            if i and "asks" in slot:  # the subject may have been the trouble
                at = i % len(slot["asks"])
                about["asks"] = slot["asks"][at:] + slot["asks"][:at]
            if slot["setting"] == "chat":
                s = chat(project, args, about)
            else:
                if why := gather.prepared(project):
                    continue
                s = gather.record(project, args, about)
            why = short(rec, slot["target_tokens"], slot["kind"]) if s["end"] == gather.COMPLETE else s["end"]
        except (OSError, ValueError, KeyError, subprocess.CalledProcessError) as e:
            why = f"{type(e).__name__}: {e} {getattr(e, 'stderr', None) or ''}".strip()
        print(f"{time.strftime('%T')} {project.name}: {slot['target_tokens'] // 1024}K {slot['kind']} {slot['setting']}, {why or 'done'}", flush=True)
        if why is None:
            return None
    return f"{project.spec['repo']} ({slot['target_tokens'] // 1024}K {slot['kind']} {slot['setting']}): {why}"


def cmd(args) -> int:
    out, work = Path(args.out).resolve(), Path(args.work).resolve()
    slots = plan(args.each)[:args.first]
    if args.write:
        return finish(out, slots)
    if not args.python or not (args.url or args.prepare):
        raise SystemExit("infer-bench: gathering needs --python, and --url unless it only prepares")
    mine = sorted(slots, key=lambda s: -s["target_tokens"])[slice(*gather.shard(args.shard))]
    python, claude, box = Path(args.python).resolve(), None, None
    if any(s["setting"] == "agent" for s in mine):
        if not (claude := shutil.which(args.claude)):
            raise SystemExit("infer-bench: Claude Code is not installed")
        claude = Path(claude).resolve()
        box = sandbox.choose(args.sandbox, python)
    projects = [gather.Project(s["project"], work, python, claude, box) for s in mine]
    work.mkdir(parents=True, exist_ok=True)
    if args.prepare:
        def ready(s: dict, p: gather.Project) -> str | None:
            if s["setting"] == "agent":
                return gather.prepared(p)
            try:
                source(p)
            except (OSError, subprocess.CalledProcessError) as e:
                return f"{p.spec['repo']}: {e} {getattr(e, 'stderr', None) or ''}"
        with ThreadPoolExecutor(4) as pool:
            failed = [f for f in pool.map(ready, mine, projects) if f]
        return report(failed, len(mine), "cannot be prepared here")
    model = gather.model_of(args.url)
    user_model = gather.model_of(args.user_url) if args.user_url else model
    if not gather.say(args.user_url or args.url, user_model, [{"role": "user", "content": "Ask a colleague, in one sentence, to look at a bug."}],
                      random.Random(0), args.user_effort, args.user_thinking_tokens):
        raise SystemExit(f"infer-bench: {user_model} wrote nothing as the user in three tries. If it thinks although it is told not to, give it "
                         "--user-effort low and more --user-thinking-tokens")
    (out / "rec").mkdir(parents=True, exist_ok=True)
    version = subprocess.run([str(claude), "--version"], capture_output=True, text=True).stdout.strip() if claude else None
    common = {"model": model, "user_model": user_model, "user_effort": args.user_effort, "chat_effort": args.chat_effort, "agent": version,
              "seed": args.seed, "engine_version": args.engine_version, "prompts": wording()}
    with ThreadPoolExecutor(args.parallel) as pool:
        failed = [f for f in pool.map(lambda s, p: one(s, p, args, common), mine, projects) if f]
    code = report(failed, len(mine), "were not recorded")
    return code if args.shard else finish(out, slots)


def wording() -> str:
    return hashlib.sha256(repr((gather.USER, gather.AREAS, gather.KINDS, USER, SIZE, SYSTEM, BRIEF, CHAT)).encode()).hexdigest()[:12]


def report(failed: list[str], n: int, what: str) -> int:
    if failed:
        print(f"{len(failed)} of {n} sessions {what}:\n" + "\n".join(failed))
    return 1 if failed else 0


def finish(out: Path, slots: list[dict]) -> int:
    """Write the set from the plan's complete recordings, in its order, and say what is missing."""
    found = [(s, r) for s in slots if (r := done(out / "rec" / s["project"]["repo"].split("/")[1]))]
    if not found:
        raise SystemExit(f"infer-bench: {out}/rec holds no complete session")
    own = ("kind", "setting", "target_tokens")
    abouts = [{k: v for k, v in r["about"].items() if k not in (*own, "asks", "try")} for _, r in found]
    agent = next((a["agent"] for a in abouts if a["agent"]), None)
    abouts = [{**a, "agent": a["agent"] or agent} for a in abouts]  # a job with chats alone does not ask for its version
    if any(a != abouts[0] for a in abouts):
        raise SystemExit("infer-bench: the sessions were not all recorded the same way (their session.json differ in `about`)")
    m = gather.write_set(out, [(s["project"], r) for s, r in found], [{k: s[k] for k in own} for s, _ in found], **abouts[0])
    print(f"{len(found)} of {len(slots)} sessions, {m['turns']} turns, {m['output_tokens']} output tokens\n")
    print(f"{'length':>6} {'setting':<7} {'kind':<7} {'sessions':>8} {'last prompt':>17} {'turns':>7} {'messages':>8} {'copied':>7} {'thinking':>8} {'reply':>6} {'from before':>11}")
    for key in sorted({tuple(s[k] for k in ("target_tokens", "setting", "kind")) for s in slots}, key=lambda k: (k[0], k[1], KINDS.index(k[2]))):
        x = [s for s in m["sessions"] if (s["target_tokens"], s["setting"], s["kind"]) == key]
        n = sum((s["target_tokens"], s["setting"], s["kind"]) == key for s in slots)
        mean = lambda k: sum(s[k] for s in x) / len(x)  # noqa: B023, E731  used at once
        print(f"{key[0] // 1024:>5}K {key[1]:<7} {key[2]:<7} {f'{len(x)}/{n}':>8} " + (
            f"{min(s['end_tokens'] for s in x):>8}-{max(s['end_tokens'] for s in x):<8} {mean('turns'):>7.1f} {mean('user_messages'):>8.1f} {mean('copied'):>7.0%} "
            f"{mean('thinking'):>8.0%} {mean('copied_reply'):>6.0%} {mean('copied_earlier'):>11.0%}" if x else ""))
    ends = Counter("not a session of its length" if end == gather.COMPLETE else end.split(":")[0] for f in (out / "failed").glob("*/session.json")
                   for end in [json.loads(f.read_text())["end"]])
    if ends:
        print("\ntries that were recorded again: " + "; ".join(f"{n} x {end}" for end, n in ends.most_common()))
    return 0 if len(found) == len(slots) else 1
