import gzip
import io
import json
import random
import statistics
import subprocess
import sys
import threading
import time
from collections import Counter
from http.server import ThreadingHTTPServer
from pathlib import Path
from types import SimpleNamespace

import pytest

from evals import mock_server
from evals.infer_bench import copying, gather, jail, lengths, memory, replay, report, run, sandbox, spec


class Server(mock_server.Handler):
    """The mock chat server with Hibana-style speculation counters: 8 tokens a reply in 2 verify rounds."""
    stats = {"rounds": 0, "proposed": 0, "accepted": 0, "emitted": 0}

    def do_GET(self):
        if self.path == "/get_server_info":
            return self.reply(200, {"engine": "mock", "spec_stats": dict(self.stats)})
        return super().do_GET()

    def do_POST(self):
        super().do_POST()
        if self.path == "/v1/chat/completions":
            for k, v in (("rounds", 2), ("proposed", 8), ("accepted", 6), ("emitted", 8)):
                self.stats[k] += v


@pytest.fixture
def server():
    srv = ThreadingHTTPServer(("127.0.0.1", 0), Server)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    yield f"http://127.0.0.1:{srv.server_address[1]}"
    srv.shutdown()


@pytest.fixture
def made(tmp_path, monkeypatch):
    """A set as gather writes it, of nine sessions of twelve turns: the three kinds, ending at 8K, 32K and 128K. Pauses are short."""
    monkeypatch.setattr(replay, "PERSON", (0.05, 0.1))
    out, sessions = tmp_path / "set", []
    out.mkdir()
    for kind in spec.KINDS:
        for k in (8, 32, 128):
            messages, rows = [{"role": "system", "content": "You code."}, {"role": "user", "content": f"{kind} {k}"}], []
            for i in range(12):
                rows.append({"turn_id": f"{kind}-{k}:{i}", "upto": len(messages), "recorded_prompt_tokens": k * 1024 * (i + 1) // 12,
                             "target_output_tokens": 20, **({"then": "tool", "tool_seconds": 0.01} if i % 2 else {"then": "user"})})
                messages += [{"role": "assistant", "content": f"said {i}", "reasoning_content": f"thought {i}"}, {"role": "user", "content": f"result {i}"}]
            sessions.append({"task_id": f"{kind}-{k}", "kind": kind, "target_tokens": k * 1024, "tools": [], "messages": messages, "rows": rows})
    (out / "sessions.jsonl").write_text("".join(json.dumps(s) + "\n" for s in sessions))
    (out / "manifest.json").write_text(json.dumps({"sha256": gather.digest(out / "sessions.jsonl")}))
    return out


def bench(server, made, out, config="rsi", *more):
    assert run.main(["run", config, "--set", str(made), "--url", server, "--engine", "hibana", "--out", str(out), *more]) == 0
    return out


def log(run_dir, load):
    return [json.loads(x) for x in (run_dir / "loads" / load / "requests.jsonl").read_text().splitlines()]


def edit(run_dir, change, **point):
    """Rewrite every log of a run with `change(record)` and summarize it again, as another engine's run."""
    for path in (run_dir / "loads").glob("*/point.json"):
        recs, old = log(run_dir, path.parent.name), json.loads(path.read_text())
        for r in recs:
            change(r)
        path.with_name("requests.jsonl").write_text("".join(json.dumps(r) + "\n" for r in recs))
        path.write_text(json.dumps({**old, **replay.summarize(recs, old["agents"], old["turns"]), **point}))


def test_a_realistic_run_scores_the_same_turns_every_time_and_keeps_every_agent_at_work(server, made, tmp_path, capsys):
    a, b = bench(server, made, tmp_path / "a"), bench(server, made, tmp_path / "b")
    logs = [log(r, "realistic-4") for r in (a, b)]
    scored = [[(r["agent"], r["turn"], r["item"]) for r in x if r["scored"]] for x in logs]
    assert scored[0] == scored[1] and [t for _, t, _ in scored[0]] == [0, 1, 2, 3, 4, 5] * 4
    last = max(r["sent"] for r in logs[0] if r["scored"])  # no agent stops while another still has scored turns to send
    assert all(max(r["done"] + r["pause"] for r in logs[0] if r["agent"] == i) >= last for i in range(4))
    assert {r["pause"] == 0.01 for r in logs[0]} == {True, False}
    point = json.loads((a / "loads/realistic-4/point.json").read_text())
    assert point["tok_s"] < 4 * 20 * 24 / point["work_s"]  # the pauses are in the throughput
    assert point["speculation"]["accept_length"] == pytest.approx(4.0)
    r = report.report([b], a)
    assert r["speedup"]["ratio"] > 0 and {x["part"] for x in r["parts"]} >= {"new", "mixed", "copied"} and "speedup: x" in report.render(r)
    before = (a / "loads/realistic-4/requests.jsonl").stat().st_mtime_ns
    bench(server, made, a)  # finished loads are not run again
    assert (a / "loads/realistic-4/requests.jsonl").stat().st_mtime_ns == before
    with pytest.raises(SystemExit, match="holds another run"):
        run.main(["run", "rsi", "--set", str(made), "--url", server, "--engine", "hibana", "--out", str(a), "--seed", "1"])


def test_fixed_runs_send_one_turn_a_session_at_the_context_asked_for(server, made, tmp_path):
    out = bench(server, made, tmp_path / "f", "fixed", "--batch", "1,4", "--context", "8k,32k")
    assert json.loads((out / "run.json").read_text())["loads"] == ["8k-context-1", "8k-context-4", "32k-context-1", "32k-context-4"]
    for k, sessions in ((8, 6), (32, 6)):  # the shorter sessions do not reach 32K, and 8K falls between two turns of the longest
        one, four = ({r["item"]: r for r in log(out, f"{k}k-context-{n}") if r["scored"]} for n in (1, 4))
        assert one.keys() == four.keys() and len(one) == len({r["task"] for r in one.values()})
        tasks = {t["task_id"]: t for t in gather.load(made)}
        for item, r in one.items():
            [x] = [x for x in tasks[r["task"]]["rows"] if x["turn_id"] == item]
            assert abs(x["recorded_prompt_tokens"] - k * 1024) <= replay.NEAR * k * 1024
    r = report.report([out], out)
    assert set(r["groups"]) == {"8k context", "32k context"} and r["speedup"]["ratio"] == pytest.approx(1.0) and not r["parts"]
    for more, why in ((["fixed", "--batch", "10"], "need as many sessions"), (["fixed", "--context", "100k", "--batch", "9"], "need as many sessions"),
                      (["rsi", "--batch", "4"], "belong to the fixed")):
        with pytest.raises(SystemExit, match=why):
            run.main(["run", *more, "--set", str(made), "--url", server, "--out", str(tmp_path / "no")])


def test_fixed_turns_are_the_same_at_every_load_and_never_cached(made):
    tasks = gather.load(made)
    picks = replay.quarters(tasks[0], 0)
    at = [tasks[0]["rows"][i]["recorded_prompt_tokens"] for i in picks]
    assert [(x - 1) // 2048 for x in at] == [0, 1, 2, 3] and picks == replay.quarters(tasks[0], 0)
    for n, k in ((1, 1), (1, 2), (4, 4), (6, 2)):
        plan = replay.rounds(6, n, k, 0)
        scored = [(j, q) for r in plan for j, q, s in r if s]
        assert len(scored) == len(set(scored)) == 6 * k and all(len({j for j, _, _ in r}) == n for r in plan)
    # the turn before stays as it was, so its text is cached; what follows it is not
    own = replay.marked(tasks[0], 5, "ab")
    assert own["messages"][:10] == tasks[0]["messages"][:10] and own["messages"][10]["reasoning_content"] == "[ab] thought 4"
    assert tasks[0]["messages"][10]["content"] == "said 4" and own["messages"][10]["content"] == "[ab] said 4"


def test_a_full_run_has_the_realistic_loads_and_nine_diagnostic_frontiers():
    full = spec.loads("full", (), ())
    assert [x.agents for x in full if x.group == "realistic"] == [4, 16, 64, 128]
    assert len({x.group for x in full}) == 10 and len({x.name for x in full}) == len(full) == 4 + 9 * 3
    many = [{"task_id": f"{k}{t}{i}", "kind": k, "target_tokens": t * 1024, "rows": [{"recorded_prompt_tokens": t * 512}, {"recorded_prompt_tokens": t * 1024}]}
            for k in spec.KINDS for t in (1, 2, 4, 8) for i in range(9)]
    got = replay.chosen(many, next(x for x in full if x.name == "mixed-1k-8k-16"), 0)
    assert {t["kind"] for t, _ in got} == {"mixed"} and set(Counter(t["target_tokens"] for t, _ in got).values()) == {4}


def test_pauses_are_the_tools_own_or_a_persons_and_the_same_in_every_run():
    s = spec.Spec("full", "", ())
    assert replay.pause({"turn_id": "a", "then": "tool", "tool_seconds": 2.5}, s) == 2.5
    assert replay.pause({"turn_id": "a", "then": "tool", "tool_seconds": 1000}, s) == s.pause_cap
    person = [replay.pause({"turn_id": str(i), "then": "user"}, s) for i in range(2000)]
    assert statistics.median(person) == pytest.approx(84, rel=0.12) and max(person) == s.pause_cap
    assert person[:5] == [replay.pause({"turn_id": str(i), "then": "user"}, s) for i in range(5)]


def test_the_number_follows_the_time_the_same_work_takes(server, made, tmp_path):
    import shutil
    ref = bench(server, made, tmp_path / "ref")

    def set_time(r):  # 10 s to the first token, then 41 tokens in 10 s, as many as recorded
        t = 100.0 * r["turn"]
        r.update(sent=t, chunks=[[t + 10, 60], [t + 20, 60]], done=t + 20, target=40, pause=0, usage={**r["usage"], "completion_tokens": 41})
    edit(ref, set_time, memory_gib=80.0)

    def other(name, change, **point):
        out = tmp_path / name
        shutil.copytree(ref, out)
        edit(out, change, **point)
        return out
    at = lambda *runs, **kw: report.report(list(runs), ref, **kw)  # noqa: E731
    assert at(other("same", lambda r: None))["score"] == pytest.approx(1.0)

    def half(r):
        s = r["sent"]
        r.update(chunks=[[s + 5, 60], [s + 10, 60]], done=s + 10)
    fast = other("fast", half)
    assert at(fast)["score"] == pytest.approx(2.0)
    # memory is free to spend up to the cap: over it, or not measured, there is no score
    for gib, why in ((100.5, "over the 100 GiB cap"), (None, "memory not measured")):
        r = at(other(f"held{gib}", half, memory_gib=gib), cap=100.0)
        assert r["score"] is None and why in " ".join(r["reasons"])
    # replies half or twice as long at the same pace are the same work, and are shown
    for name, n in (("short", 21), ("long", 81)):
        def length(r):
            t = r["sent"] + 10
            r.update(chunks=[[t, 90], [t + (n - 1) / 4, 90]], done=t + (n - 1) / 4, usage={**r["usage"], "completion_tokens": n})
        r = at(other(name, length))
        assert r["score"] == pytest.approx(1.0) and r["loads"][0]["length"] == pytest.approx((n - 1) / 40)
    # holding the text back until it is finished raises the decode rate, not the number
    r = at(other("held", lambda r: r["chunks"][0].__setitem__(0, r["done"] - 0.1)))
    assert r["points"][0]["decode_tok_s"] > 50 and r["score"] == pytest.approx(1.0)
    # an agent left waiting costs its time even when the others gain a little
    def starve(r):
        s = r["sent"] + (100 if r["agent"] == 0 else -5)
        r.update(chunks=[[s + 10, 60], [s + 20, 60]], done=s + 20)
    assert at(other("starved", starve))["score"] < 1.0
    # tokens reported but not sent, failed turns, and a loop
    for name, change, why in (("claims", lambda r: r["usage"].update(completion_tokens=500), "characters for"),
                              ("fails", lambda r: r.update(error="HTTP 500"), "turns failed"),
                              ("loops", lambda r: r.update(text="again " * 200), "repeat themselves")):
        r = at(other(name, change))
        assert r["speedup"] is None and why in r["reasons"][0]
    # two settings, one ahead at each load: the frontier takes both
    one, two = other("one", lambda r: None), other("two", lambda r: None)
    for out, name in ((one, "realistic-4"), (two, "realistic-16")):
        shutil.copytree(fast / "loads" / name, out / "loads" / name, dirs_exist_ok=True)
    r = at(one, two)
    assert r["score"] == pytest.approx(2.0) and at(one)["score"] == pytest.approx(2 ** 0.5)
    assert [p["frontier"] for p in r["points"] if p["agents"] == 16] == [False, True]


def test_parts_are_ahead_or_behind_only_outside_their_interval():
    t = {"wait": 0.1, "tokens": 20, "target": 20, "length": 4096}
    pairs = [({**t, "decode": 1.0, "kind": k, "task": f"{k}{i % 9}"}, {**t, "decode": d, "kind": k}) for k, d in (("new", 2.0), ("copied", 0.5)) for i in range(18)]
    x = {p["part"]: p["ci95"] for p in report.parts(pairs)}
    assert x["new"][1] < 1 < x["copied"][0] and x["1k-8k"][0] < 1 < x["1k-8k"][1]


def test_engine_memory_adds_the_gpu_processes_and_what_the_server_started(tmp_path, monkeypatch):
    proc = tmp_path / "proc"
    for pid, parent, anon in ((10, 1, 1024), (11, 10, 2048), (12, 11, 1024), (99, 1, 4096)):  # 99 is not the server's
        (proc / str(pid)).mkdir(parents=True)
        (proc / str(pid) / "stat").write_text(f"{pid} (a (b) c) S {parent} 0 0")
        (proc / str(pid) / "status").write_text(f"RssAnon:\t{anon * 1024} kB\nRssFile:\t9999999 kB\nRssShmem:\t0 kB\n")
    monkeypatch.setattr(memory, "gpu_processes", lambda: {12: 90 * 1024.0})
    for pid, gib in ((10, 94.0), (None, 91.0)):
        with memory.Sampler(pid, proc) as s:
            time.sleep(0.05)
        assert s.gib == gib


def test_copied_tokens_are_those_a_lookup_names():
    old = list(range(100, 160))
    lookup = copying.Lookup()
    lookup.add(old)
    seen = {n: dict(d) for n, d in lookup.seen.items()}
    again, new = lookup.add(old[10:40], keep=False), lookup.add(list(range(500, 530)), keep=False)
    assert (lookup.ids, lookup.seen) == (old, seen)  # a reply leaves no trace in the conversation
    assert again == [False] * 3 + [True] * 27 and not any(new)  # three tokens are the shortest key


def test_a_recorded_session_becomes_a_set(tmp_path, monkeypatch):
    monkeypatch.setattr(gather, "PROJECTS", tmp_path / "projects.json")
    (tmp_path / "projects.json").write_text('{"source": "test", "projects": []}')
    out, home = tmp_path / "set", str(gather.Path.home())
    rec = out / "rec" / "click"
    rec.mkdir(parents=True)
    tools = [{"name": "Bash", "description": "run", "input_schema": {"type": "object", "properties": {"command": {"type": "string"}}}}]
    code = "\n".join(f"def part_{i}(x): return x * {i} + {i * 7}" for i in range(30))
    messages, index = [{"role": "user", "content": f"Look at {home}/repo"}], []
    said = ["Where is it? " + " ".join(f"word{i * 37}" for i in range(40)), code, "Now something else entirely: " + " ".join(f"other{i * 53}" for i in range(40))]
    for i, text in enumerate(said):
        body = {"model": "m", "system": [{"type": "text", "text": f"x-anthropic-billing-header: {i}"}, {"type": "text", "text": "You code."}],
                "messages": messages, "tools": tools}
        blocks = [{"type": "thinking", "thinking": f"thought {i}", "signature": "s"}, {"type": "text", "text": text},
                  {"type": "tool_use", "id": f"t{i}", "name": "Bash", "input": {"command": "ls"}}]
        reply = {"type": "message", "content": blocks, "stop_reason": "tool_use", "usage": {"input_tokens": 100 * (i + 1), "output_tokens": 50}}
        (rec / f"{i:06d}.req.json.gz").write_bytes(gzip.compress(json.dumps(body).encode()))
        (rec / f"{i:06d}.resp.gz").write_bytes(gzip.compress(json.dumps(reply).encode()))
        index.append({"seq": i, "t0": i, "t_end": i + 0.5, "path": "/v1/messages?beta=true", "status": 200})
        messages = [*messages, {"role": "assistant", "content": blocks},
                    {"role": "user", "content": [{"type": "tool_result", "tool_use_id": f"t{i}", "content": code}]}]
    (rec / "index.jsonl").write_text("".join(json.dumps(r) + "\n" for r in index))
    spec = {"repo": "pallets/click", "license": "BSD-3-Clause", "instance_id": "click-1"}
    m = gather.write_set(out, [(spec, {"end": "reached the length", "seconds": 1, "messages": [{}]})],
                         [{"kind": "copied", "setting": "agent", "target_tokens": 1024}], model="m")
    [s] = gather.load(out)
    assert home not in (out / "sessions.jsonl").read_text() and s["messages"][0]["content"] == "You code."
    assert [(r.get("then"), r.get("tool_seconds")) for r in s["rows"]] == [("tool", 0.5), ("tool", 0.5), (None, None)]
    shares = [r["copied_reply"] for r in s["rows"]]
    assert shares[1] > 0.8 > 0.3 > max(shares[0], shares[2]) and all(0 < r["thinking"] < 0.5 for r in s["rows"])
    assert m["sessions"][0]["kind"] == s["kind"] == "copied" and 0.3 < m["copied"] < 0.8 and m["sessions"][0]["copied_reply"] == m["copied_reply"] and m["sessions"][0]["rewritten_turns"] == 0
    assert s["messages"][2]["reasoning_content"] == "thought 0" and s["messages"][2]["tool_calls"][0]["function"]["name"] == "Bash"
    draft = " ".join(f"word{i} says {i * i % 97}" for i in range(80))  # an answer drafted in the thinking copies nothing from before
    row = {"upto": 1}
    copying.label({"tools": [], "messages": [{"role": "user", "content": "Write."}], "rows": [row]}, copying.tokenizer(),
                  lambda _: copying.reply_text({"reasoning_content": draft, "content": draft}))
    assert row["copied_reply"] > 0.9 and row["copied_earlier"] < row["copied_reply"] - 0.3
    (out / "sessions.jsonl").write_text("{}\n")
    with pytest.raises(SystemExit, match="not what its manifest names"):
        gather.load(out)


class NoSandbox:
    def command(self, rw, ro, python, port=None, setup=False):
        return []


def test_an_agent_runs_only_in_a_sandbox_that_holds():
    python = Path(sys.executable).resolve()
    bad = " ".join(sandbox.self_test(NoSandbox(), python))
    for hole in ("reads a file outside", "writes outside", "another port", "given none", "kills a process outside"):
        assert hole in bad
    if jail.abi() < 6:
        pytest.skip("this kernel has no Landlock with network rules")
    assert sandbox.self_test(sandbox.Landlock(), python) == []


def test_the_relay_carries_one_port_into_bubblewrap(server):
    import socket

    box, python, port = sandbox.Bubblewrap(), Path(sys.executable).resolve(), int(server.rsplit(":", 1)[1])
    cmd = box.command(Path("/var/tmp"), [], python, port)
    assert "--share-net" not in cmd and "--share-net" in box.command(Path("/var/tmp"), [], python, setup=True)
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        inner = s.getsockname()[1]
    get = f"import sys, urllib.request; print(urllib.request.urlopen('http://127.0.0.1:{inner}/v1/models').status); sys.exit(3)"
    r = subprocess.run([str(python), sandbox.__file__, "--relay", str(inner), box.link(port), "--", str(python), "-c", get], capture_output=True, text=True)
    assert (r.stdout.strip(), r.returncode) == ("200", 3), r.stderr


def test_the_user_is_asked_again_when_its_thinking_took_the_room(tmp_path, monkeypatch):
    replies, bodies = [("", "length"), ("Add a flag", "length"), ("Add a flag for it.", "stop")], []

    def urlopen(req, timeout):
        bodies.append(json.loads(req.data))
        text, why = replies[len(bodies) - 1]
        return io.BytesIO(json.dumps({"choices": [{"message": {"content": text}, "finish_reason": why}]}).encode())
    monkeypatch.setattr(gather.urllib.request, "urlopen", urlopen)
    project = gather.Project({"repo": "o/a", "issue": "it breaks"}, tmp_path, Path("/x/bin/python"), Path("/claude"), None)
    assert gather.next_message("http://x", "m", project, [], random.Random(0), "low", 8000, "mixed")[1] == "Add a flag for it."
    assert len({b["seed"] for b in bodies}) == 3 and bodies[0]["reasoning_effort"] == "low" and "chat_template_kwargs" not in bodies[0]
    assert bodies[0]["max_tokens"] == 9000


@pytest.mark.parametrize("size,said,end", [
    (238_000, "Prompt is too long", "reached the length"),
    (230_000, "API Error: 400 This model's maximum context length is 262144 tokens", "reached the length"),
    (230_000, "API Error: 500 the engine died", "the agent failed: API Error: 500 the engine died"),
    (40_000, "Prompt is too long", "the agent failed: Prompt is too long")])
def test_a_session_that_filled_its_window_is_complete(server, tmp_path, monkeypatch, size, said, end):
    project = gather.Project({"repo": "o/a", "issue": "", "instance_id": "a-1", "commit": "c"}, tmp_path, Path("/x/bin/python"), Path("/claude"), None)
    room = []

    def ran(*cmd, **kw):
        if cmd[0] != "/claude":
            return 0, ""
        room.append(int(kw["CLAUDE_CODE_MAX_OUTPUT_TOKENS"]))
        return 0, json.dumps({"is_error": len(room) == 2, "result": said if len(room) == 2 else "done"})
    monkeypatch.setattr(project, "run", ran)
    monkeypatch.setattr(gather, "next_message", lambda *a: ("open", "go on"))
    monkeypatch.setattr(gather, "last_usage", lambda rec: [{"prompt_tokens": size - 10_000, "completion_tokens": 0 if len(room) < 2 else 10_000}])
    args = SimpleNamespace(out=tmp_path, url=server, user_url=None, user_effort="off", user_thinking_tokens=0, seed=0, limit=262_144,
                           hours=1)
    assert gather.record(project, args, {"kind": "mixed", "target_tokens": 250_000, "try": 0, "model": "m", "user_model": "m"})["end"] == end
    assert room == [32000, min(32000, (262_144 - size + 10_000) // 2)]


def test_the_kind_sets_what_the_user_asks_for(tmp_path, monkeypatch):
    bodies = []

    def urlopen(req, timeout):
        bodies.append(json.loads(req.data)["messages"])
        return io.BytesIO(json.dumps({"choices": [{"message": {"content": "Do it."}, "finish_reason": "stop"}]}).encode())
    monkeypatch.setattr(gather.urllib.request, "urlopen", urlopen)
    project = gather.Project({"repo": "o/a", "issue": "it breaks"}, tmp_path, Path("/x/bin/python"), Path("/claude"), None)
    for kind, (work, opening, moves) in gather.KINDS.items():
        assert gather.next_message("http://x", "m", project, [], random.Random(0), "off", 0, kind)[0] == "open"
        assert opening in bodies[-1][-1]["content"] and work in bodies[-1][0]["content"] and "it breaks" in bodies[-1][0]["content"]
        assert gather.next_message("http://x", "m", project, [("a", "b")], random.Random(0), "off", 0, kind)[0] in moves
    ask = [("explain", "text layout"), ("guide", "compression")]
    assert gather.next_message("http://x", "m", project, [("a", "b")] * 2, random.Random(0), "off", 0, "new", ask)[0] == "guide"
    assert bodies[-1][-1]["content"].endswith("Subject area: compression.]")


def test_the_plan_gives_each_length_every_kind_and_each_session_its_own_work():
    slots = lengths.plan(50)
    assert len(slots) == 400 and set(Counter(s["target_tokens"] for s in slots).values()) == {50}
    assert set(Counter((s["target_tokens"], s["kind"]) for s in slots).values()) == {16, 17}
    assert len({(s["target_tokens"], s["kind"]) for s in slots[:24]}) == 24 and slots[:24] == lengths.plan(3)
    assert Counter(s["setting"] for s in slots if s["target_tokens"] == 16384) == {"agent": 25, "chat": 25}
    names = [s["project"]["repo"].split("/")[1].lower() for s in slots]
    assert len(set(names)) == 400
    asks = [a for s in slots for a in s.get("asks", ())]
    assert len(asks) == len(set(asks)) and all(len({area for _, area in s["asks"]}) == len(s["asks"]) for s in slots if s["kind"] == "new")
    assert all("path" in s["project"] for s in slots if s["setting"] == "chat")
    listed = [p["repo"] for p in json.loads(gather.PROJECTS.read_text())["projects"]]
    assert all(s["project"]["repo"] in listed for s in slots if (s["setting"], s["kind"]) == ("agent", "mixed"))
    for i in range(4):
        assert len({s["target_tokens"] for s in sorted(slots, key=lambda s: -s["target_tokens"])[slice(*gather.shard(f"{i}/40"))]}) == 8


def test_code_to_paste_starts_at_the_fix_and_keeps_whole_functions():
    text = "import os\n\n" + "".join(f"@wraps\ndef part_{i}(x):\n    return x * {i}\n\n" for i in range(20))
    first, *rest = lengths.pieces(text, 100, 23)
    assert first.startswith("@wraps\ndef part_5(x)") and all(p.startswith(("@wraps\ndef", "import os")) for p in rest)
    assert sorted("\n".join([first, *rest]).split()) == sorted(text.split())
    assert len(lengths.pieces("def f():\n" + "    x = 1\n" * 500, 200, 1)[0]) <= 300


def test_a_planned_chat_ends_at_its_length_and_is_tried_again(tmp_path, monkeypatch):
    asked, big = [], [True]

    def urlopen(req, timeout):
        body = json.loads(req.data)
        size = sum(len(m["content"]) for m in body["messages"]) // 4
        if body["messages"][0]["content"].startswith("You are a coding assistant"):
            asked.append(body["messages"])
            words = 900 if big else 90  # the first try jumps over the length
            big.clear()
            message = {"content": " ".join(f"w{i}" for i in range(words)), "reasoning_content": "hm"}
        else:
            message = {"content": "Rewrite it."}
        return io.BytesIO(json.dumps({"choices": [{"message": message, "finish_reason": "stop"}], "usage": {"prompt_tokens": size, "completion_tokens": 100}}).encode())
    monkeypatch.setattr(gather.urllib.request, "urlopen", urlopen)
    monkeypatch.setattr(gather, "model_of", lambda url: "m")
    monkeypatch.setattr(lengths, "source", lambda project: "".join(f"def part_{i}(x):\n    return x * {i}\n\n" for i in range(200)))
    [slot] = [s for s in lengths.plan(3) if (s["target_tokens"], s["kind"]) == (1024, "copied")]
    monkeypatch.setattr(lengths, "plan", lambda each: [slot])
    args = ["gather", "--url", "http://x", "--each", "3", "--out", str(tmp_path / "set"), "--work", str(tmp_path / "work"), "--python", sys.executable]
    assert run.main(args) == 0
    [s] = gather.load(tmp_path / "set")
    assert (s["kind"], s["setting"], s["target_tokens"]) == ("copied", "chat", 1024) and 512 <= s["rows"][-1]["recorded_prompt_tokens"] <= 1024
    assert "```python\ndef part_" in s["messages"][1]["content"] and not any("reasoning_content" in m for m in s["messages"]) and s["rows"][0]["thinking"] > 0
    assert len(list((tmp_path / "set" / "failed").iterdir())) == 1
    n = len(asked)
    assert run.main(args) == 0 and len(asked) == n  # nothing is recorded twice
    [m] = json.loads((tmp_path / "set" / "manifest.json").read_text())["sessions"]
    assert m["end_tokens"] == s["rows"][-1]["recorded_prompt_tokens"] and m["kind"] == "copied"


def test_a_planned_agent_session_keeps_the_turns_that_fit(tmp_path, monkeypatch):
    rec, messages, index = tmp_path / "rec", [{"role": "user", "content": "go"}], []
    rec.mkdir()
    for i, size in enumerate((6000, 9000, 15_000, 21_000)):
        reply = {"type": "message", "content": [{"type": "text", "text": f"step {i}"}], "stop_reason": "end_turn", "usage": {"input_tokens": size, "output_tokens": 5}}
        tools = [{"name": "Bash", "input_schema": {}}]
        (rec / f"{i:06d}.req.json.gz").write_bytes(gzip.compress(json.dumps({"messages": messages, "tools": tools}).encode()))
        (rec / f"{i:06d}.resp.gz").write_bytes(gzip.compress(json.dumps(reply).encode()))
        index.append({"seq": i, "t0": i, "t_end": i + 1, "path": "/v1/messages", "status": 200})
        messages = [*messages, {"role": "assistant", "content": f"step {i}"}, {"role": "user", "content": "go"}]
    (rec / "index.jsonl").write_text("".join(json.dumps(r) + "\n" for r in index))
    s = gather.session(rec, {"repo": "o/a", "license": "MIT", "instance_id": "a-1"}, copying.tokenizer(), 16_384)
    assert [r["recorded_prompt_tokens"] for r in s["rows"]] == [6000, 9000, 15_000] and len(s["messages"]) == 5
    for first, why in ((9000, None), (21_000, "nothing asked for was done")):  # the first message was answered within the length, or not
        (rec / "session.json").write_text(json.dumps({"messages": [{"prompt_tokens": first}]}))
        assert lengths.short(rec, 16_384, "mixed") is None and (lengths.short(rec, 16_384, "new") or "").startswith(why or "")
        assert (lengths.short(rec, 16_384, "new") is None) == (why is None)
    assert "4 turns fit" in lengths.short(rec, 131_072, "new") and "4 turns fit" in lengths.short(rec, 32_768, "new")
    code, _ = gather.spawn(["sleep", "30"], tmp_path, {"PATH": "/usr/bin:/bin"}, 20, lambda: True)
    assert code is None
