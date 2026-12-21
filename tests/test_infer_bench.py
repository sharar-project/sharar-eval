import json
import threading
from http.server import ThreadingHTTPServer

import pytest

from evals import mock_server
from evals.infer_bench import metrics, run, spec


def rec(stream, sent, chunks, n=None, text="a fine answer", **kw):
    usage = {"completion_tokens": n if n is not None else len(chunks), "prompt_tokens": 10}
    return {"stream": stream, "sent": sent, "chunks": chunks, "done": chunks[-1][0] if chunks else sent, "usage": usage,
            "text": text, "reasoning": "", "finish": "stop", "error": None, **kw}


def test_window_runs_from_the_last_stream_decoding_to_the_first_stream_draining():
    recs = [rec(0, 0.0, [[1.0, 1], [2.0, 1]]), rec(0, 2.0, [[3.0, 1], [6.0, 1]]),   # stream 0 drains at 6
            rec(1, 0.0, [[1.5, 1], [4.0, 1]]), rec(1, 4.0, [[5.0, 1], [8.0, 1]])]   # stream 1 starts decoding at 1.5
    assert metrics.window(recs) == (1.5, 6.0)
    s = metrics.summarize(recs, 2)
    # tokens at 1.5, 2, 3, 4, 5, 6 fall in [1.5, 6]; 1.0 and 8.0 do not: 6 tokens over 4.5 s
    assert s["steady_tps"] == pytest.approx(6 / 4.5, abs=0.01)
    assert s["invalid"] is None


def test_tokens_follow_the_text_of_each_chunk():
    # one chunk carrying three times the text of the other carries three times the tokens (speculative bursts)
    assert metrics.chunk_tokens(rec(0, 0.0, [[1.0, 3], [2.0, 1]], n=8)) == [(1.0, 6.0), (2.0, 2.0)]


def test_a_cell_without_a_window_or_with_flagged_replies_is_invalid():
    loop = "the same phrase again " * 60
    recs = [rec(0, 0.0, [[1.0, 1], [2.0, 1]], text=loop), rec(1, 0.0, [[3.0, 1], [4.0, 1]])]
    assert metrics.flags(recs[0]) == ["repetitive"]
    assert metrics.flags(recs[1]) == []
    reasons = metrics.summarize(recs, 2)["invalid"]
    assert any("flagged" in r for r in reasons) and any("window" in r for r in reasons)


def test_sampling_and_dispatch_are_parsed_and_part_of_the_hash():
    a = spec.build("smoke")
    b = spec.build("smoke", sampling="1.0,0.95,20")
    assert spec.sampling("1.0,0.95,20") == {"temperature": 1.0, "top_p": 0.95, "top_k": 20}
    assert a.digest() != b.digest()
    assert spec.build("cache").dispatch == ("sessions:8/8", "sessions:32/8", "sessions:64/8")
    for bad in ("poisson:2", "sessions:2/4", "closed:0"):
        with pytest.raises(SystemExit):
            spec.build("smoke", dispatch=(bad,))


class SpecHandler(mock_server.Handler):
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
    srv = ThreadingHTTPServer(("127.0.0.1", 0), SpecHandler)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    yield f"http://127.0.0.1:{srv.server_address[1]}"
    srv.shutdown()


def test_run_logs_every_request_reads_tau_and_resumes(server, tmp_path, capsys):
    out = tmp_path / "run"
    args = ["run", "--url", server, "--preset", "smoke", "--engine", "hibana", "--out", str(out)]
    assert run.main(args) == 0
    cells = sorted(p.name for p in (out / "cells").iterdir())
    assert cells == ["chat-short-closed1", "chat-short-closed4", "code-short-closed1", "code-short-closed4"]
    cell = json.loads((out / "cells/code-short-closed4/cell.json").read_text())
    assert cell["requests"] == 8 and cell["invalid"] is None
    assert cell["spec"]["accept_length"] == pytest.approx(4.0)  # 8 emitted over 2 request-rounds, per request
    logged = [json.loads(line) for line in (out / "cells/code-short-closed4/requests.jsonl").read_text().splitlines()]
    assert len(logged) == 8 and all("messages" not in r["request"] and r["text"] for r in logged)
    assert len({r["stream"] for r in logged}) == 4

    capsys.readouterr()
    assert run.main(args) == 0  # a rerun skips finished cells
    assert "code-short" not in capsys.readouterr().out.split("cells into")[1]
    with pytest.raises(SystemExit, match="another run"):
        run.main([*args, "--sampling", "1.0,0.95,20"])


def write_run(root, spec_hash, cells):
    """A run directory as `infer-bench run` writes it: run.json, and per cell cell.json and requests.jsonl."""
    (root / "cells").mkdir(parents=True)
    (root / "run.json").write_text(json.dumps({"spec_hash": spec_hash, "engine": "mock", "model": "m"}))
    for name, (steady, recs) in cells.items():
        cell = root / "cells" / name
        cell.mkdir()
        (cell / "cell.json").write_text(json.dumps({"cell": name, "steady_tps": steady, "per_request_tps_p50": steady,
                                                    "spec": None, "invalid": None}))
        (cell / "requests.jsonl").write_text("".join(json.dumps(r) + "\n" for r in recs))


def numbers(answers, gold="7"):
    return [{"index": i, "item": f"gsm8k:{i}", "text": f"So it is\nAnswer: {a}", "error": None,
             "grade": {"kind": "number", "gold": gold}} for i, a in enumerate(answers)]


def test_grade_scores_the_reply_and_compare_pairs_requests_into_a_verdict(tmp_path):
    from evals.infer_bench import grade
    ruler = [{"index": 0, "item": "niah:0", "text": "the value is 1234567", "error": None,
              "grade": {"kind": "ruler2", "match": "all", "expected": ["1234567"], "group": "niah_basic"}}]
    write_run(tmp_path / "base", "h", {"gsm8k-short-closed4": (100.0, numbers(["7"] * 40)), "ruler-8k-closed1": (50.0, ruler)})
    write_run(tmp_path / "cand", "h", {"gsm8k-short-closed4": (130.0, numbers(["7"] * 25 + ["8"] * 15)),
                                       "ruler-8k-closed1": (60.0, ruler)})
    g = grade.grade_run(tmp_path / "cand")
    assert g["gsm8k-short-closed4"]["mean"] == pytest.approx(62.5)
    assert g["ruler-8k-closed1"]["mean"] == 100.0 and g["ruler-8k-closed1"]["by_group"] == {"niah_basic": 100.0}
    r = grade.compare(tmp_path / "base", tmp_path / "cand")
    gsm = next(c for c in r["cells"] if c["cell"] == "gsm8k-short-closed4")
    assert gsm["steady_ratio"] == pytest.approx(1.3)
    assert gsm["quality"]["losses"] == 15 and gsm["quality"]["p"] < 0.05
    assert r["verdict"] == "worse" and r["pooled"]["delta"] == pytest.approx(-37.5)
    write_run(tmp_path / "other", "x", {"gsm8k-short-closed4": (90.0, numbers(["8"] * 40))})
    assert grade.compare(tmp_path / "base", tmp_path / "other")["verdict"] == "not graded"  # another spec: speed only


def test_record_convert_then_replay_as_sessions(server, tmp_path):
    from evals import agent_traffic
    from evals.infer_bench import client, sessions
    rec = tmp_path / "rec"
    proxy = agent_traffic.Recorder("127.0.0.1", 0, server, rec)
    threading.Thread(target=proxy.serve_forever, daemon=True).start()
    via = f"http://127.0.0.1:{proxy.server_address[1]}"
    for task in ("fix the parser", "write the docs"):  # two conversations of three turns each
        msgs = [{"role": "system", "content": "You are an agent."}, {"role": "user", "content": task}]
        for _ in range(3):
            r = client.stream(via, {"model": "mock-model", "messages": msgs, "max_tokens": 16}, 0.0)
            msgs += [{"role": "assistant", "content": r["text"]}, {"role": "user", "content": "tool output"}]
    proxy.shutdown()
    replay = tmp_path / "replay"
    assert sessions.convert([rec], replay) == {"conversations": 2, "turns": 6, "skipped": 0}
    rows = [json.loads(x) for x in next((replay / "traces").iterdir()).read_text().splitlines()]
    assert [len(r["messages"]) for r in rows] == [2, 4, 6] and rows[0]["target_output_tokens"] == 8
    manifest = json.loads((replay / "manifest-arm64.json").read_text())
    assert manifest["serving"][0]["upstream"] == server and manifest["serving"][0]["models"] == ["mock-model"]

    out = tmp_path / "run"
    assert run.main(["run", "--url", server, "--corpus", f"recorded:{replay}", "--dispatch", "sessions:2/1",
                     "--duration", "2", "--engine", "hibana", "--out", str(out)]) == 0
    cell = json.loads((out / "cells/recorded-replay-replay-sessions2x1/cell.json").read_text())
    assert cell["sessions"] == 2 and cell["requests"] > 0 and cell["invalid"] is None
    assert cell["spec"]["accept_length"] == pytest.approx(4.0)


def write_recording(root, exchanges):
    """A proxy recording: per (path, request, raw response) an index line and the gzipped request and response."""
    import gzip
    root.mkdir()
    (root / "serving.json").write_text(json.dumps({"upstream": "http://up", "models": ["m"]}))
    lines = []
    for seq, (path, req, raw) in enumerate(exchanges):
        (root / f"{seq:06d}.req.json.gz").write_bytes(gzip.compress(json.dumps(req).encode()))
        (root / f"{seq:06d}.resp.gz").write_bytes(gzip.compress(raw))
        lines.append(json.dumps({"seq": seq, "t0": 10.0 * seq, "t_end": 10.0 * seq + 2, "path": path, "status": 200}))
    (root / "index.jsonl").write_text("\n".join(lines) + "\n")


def sse(*events):
    return "".join(f"event: {e['type']}\ndata: {json.dumps(e)}\n\n" for e in events).encode()


def test_record_convert_reads_anthropic_messages_beside_openai_chat(tmp_path):
    from evals.infer_bench import sessions
    system = [{"type": "text", "text": "You are Claude Code.", "cache_control": {"type": "ephemeral"}}]
    tools = [{"name": "Bash", "description": "run", "input_schema": {"type": "object", "required": ["command"]}},
             {"type": "web_search_20250305", "name": "web_search"}]
    task = {"role": "user", "content": [{"type": "text", "text": "fix the parser"}]}
    call = {"role": "assistant", "content": [{"type": "thinking", "thinking": "hmm"}, {"type": "text", "text": "Running."},
                                             {"type": "tool_use", "id": "tu1", "name": "Bash", "input": {"command": "ls"}}]}
    result = {"role": "user", "content": [{"type": "tool_result", "tool_use_id": "tu1",
                                           "content": [{"type": "text", "text": "a.py"}]}, {"type": "text", "text": "go on"}]}
    first = {"model": "claude-x", "system": system, "tools": tools, "messages": [task], "stream": True}
    streamed = sse({"type": "message_start", "message": {"usage": {"input_tokens": 5, "cache_read_input_tokens": 100,
                                                                   "output_tokens": 1}}},
                   {"type": "content_block_start", "index": 0, "content_block": {"type": "text", "text": ""}},
                   {"type": "message_delta", "delta": {"stop_reason": "tool_use"}, "usage": {"output_tokens": 42}})
    second = {**first, "messages": [task, call, result], "stream": False}
    whole = json.dumps({"type": "message", "content": [{"type": "text", "text": "done"}],
                        "usage": {"input_tokens": 7, "cache_creation_input_tokens": 3, "output_tokens": 9}}).encode()
    chat = {"model": "m", "messages": [{"role": "user", "content": "hi"}], "stream": True}
    chat_raw = b'data: {"choices": [], "usage": {"prompt_tokens": 3, "completion_tokens": 4}}\n\ndata: [DONE]\n\n'
    rec = tmp_path / "rec"
    write_recording(rec, [("/v1/messages?beta=true", first, streamed), ("/v1/messages/count_tokens", first, b"{}"),
                          ("/v1/messages?beta=true", second, whole), ("/v1/chat/completions", chat, chat_raw)])
    replay = tmp_path / "replay"
    assert sessions.convert([rec], replay) == {"conversations": 2, "turns": 3, "skipped": 1}
    manifest = json.loads((replay / "manifest-arm64.json").read_text())
    assert manifest["formats"] == {"openai": 1, "anthropic": 2} and manifest["serving"][0]["upstream"] == "http://up"
    assert manifest["models"] == ["claude-x", "m"]
    task_id = next(t["task_id"] for t in manifest["tasks"] if t["first_model"] == "claude-x")
    turns = [json.loads(x) for x in (replay / "traces" / f"{task_id}.jsonl").read_text().splitlines()]
    assert [t["target_output_tokens"] for t in turns] == [42, 9]  # the stream's last message_delta, then usage
    assert [t["recorded_prompt_tokens"] for t in turns] == [105, 10]  # input plus cache read and written
    assert turns[0]["tools"] == [{"type": "function", "function": {"name": "Bash", "description": "run",
                                                                    "parameters": tools[0]["input_schema"]}}]
    assert turns[1]["messages"] == [
        {"role": "system", "content": "You are Claude Code."}, {"role": "user", "content": "fix the parser"},
        {"role": "assistant", "content": "Running.", "tool_calls": [
            {"id": "tu1", "type": "function", "function": {"name": "Bash", "arguments": '{"command": "ls"}'}}]},
        {"role": "tool", "tool_call_id": "tu1", "content": "a.py"}, {"role": "user", "content": "go on"}]


@pytest.fixture
def no_key(monkeypatch):
    for prefix in ("HIBANA_", "SHARAR_"):
        for name in ("INFER_BENCH_HIDDEN_KEY", "INFER_BENCH_HIDDEN_KEY_FILE"):
            monkeypatch.delenv(prefix + name, raising=False)
    return monkeypatch


def test_hidden_split_is_keyed_disjoint_and_refused_without_its_key(no_key, tmp_path):
    from evals.infer_bench import corpora, hidden
    rows = [{"id": f"item:{i}"} for i in range(500)]
    assert hidden.select(rows, "public", None) == rows  # no key, no hidden split
    with pytest.raises(SystemExit, match="needs its key"):
        hidden.select(rows, "hidden", None)
    with pytest.raises(SystemExit, match="needs its key"):
        spec.build("rsi")
    public = spec.build("smoke")

    no_key.setenv("HIBANA_INFER_BENCH_HIDDEN_KEY", "release-1")
    pub, hid = ({r["id"] for r in hidden.select(rows, s, hidden.key())} for s in ("public", "hidden"))
    assert not pub & hid and len(pub | hid) == 500 and 70 < len(hid) < 130  # SHARE of 500 is 100
    assert hid == {r["id"] for r in hidden.select(rows, "hidden", b"release-1")}  # the key alone decides
    assert hid != {r["id"] for r in hidden.select(rows, "hidden", b"release-2")}  # a new key rotates it
    # every corpus goes through the split: the public requests never draw a hidden item
    pub_code = {it["id"] for it in corpora.items("code", "short", 40, "t")}
    hid_code = {it["id"] for it in corpora.items("code", "short", 40, "t", "hidden")}
    assert pub_code and hid_code and not pub_code & hid_code and len(pub_code | hid_code) == 8
    keyed = spec.build("smoke")
    assert keyed.split_key == hidden.fingerprint(b"release-1") and "release-1" not in json.dumps(keyed.as_dict())
    assert len({public.digest(), keyed.digest(), spec.build("smoke", split="hidden").digest()}) == 3
    assert spec.build("rsi").split == "hidden" and spec.build("rsi").cells == spec.build("standard").cells
    no_key.delenv("HIBANA_INFER_BENCH_HIDDEN_KEY")
    (tmp_path / "key").write_text("release-1\n")
    no_key.setenv("SHARAR_INFER_BENCH_HIDDEN_KEY_FILE", str(tmp_path / "key"))
    assert spec.build("smoke").split_key == keyed.split_key  # a key file is the same key


def test_standard_preset_runs_exactly_the_headline_cells(no_key):
    from evals.infer_bench import scorecard
    std = spec.build("standard")
    assert [tuple(c.split()) for c in std.cells] == [(c["corpus"], c["context"], c["dispatch"]) for c in scorecard.headline()]
    assert 8 <= len(std.cells) <= 10 and spec.for_corpus(std, "math500").thinking == "on"
    assert spec.for_corpus(std, "code").thinking == "off"
    explicit = spec.build(None, corpus=("code",), cells=("code short closed:1", "agent replay sessions:8/4"))
    assert run.cells(explicit) == [("code", "short", "closed:1"), ("agent", "replay", "sessions:8/4")]
    with pytest.raises(SystemExit):
        run.cells(spec.build(None, corpus=("ruler",), cells=("ruler 256k closed:1",)))


def headline_run(root, split="hidden", steady=None, invalid=(), missing=(), engine_version="v1"):
    """A run directory holding the headline cells, as `infer-bench run --preset rsi` writes it."""
    from evals.infer_bench import scorecard
    (root / "cells").mkdir(parents=True)
    (root / "run.json").write_text(json.dumps({"spec_hash": f"h-{split}", "engine": "hibana", "model": "m",
                                               "engine_version": engine_version, "spec": {"split": split}}))
    for k, c in enumerate(scorecard.headline()):
        if c["cell"] in missing:
            continue
        (root / "cells" / c["cell"]).mkdir()
        s = (steady or {}).get(c["cell"], 10.0 * (k + 1))
        (root / "cells" / c["cell"] / "cell.json").write_text(json.dumps({
            "cell": c["cell"], "steady_tps": s, "per_request_tps_p50": s / 2, "ttft_p50_s": 0.1,
            "spec": {"accept_length": 3.0}, "invalid": ["2 requests failed"] if c["cell"] in invalid else None}))
    return root


def test_scorecard_badges_each_headline_cell_from_the_gate(tmp_path, capsys):
    from evals.infer_bench import scorecard
    names = [c["cell"] for c in scorecard.headline()]
    r = headline_run(tmp_path / "run", invalid=(names[1],), missing=(names[2],))
    (tmp_path / "gate").mkdir()
    (tmp_path / "gate" / "gate.json").write_text(json.dumps({"verdict": "passed", "level": "L2"}))
    card = scorecard.scorecard(r, scorecard.load_gate(tmp_path / "gate")[0])
    assert [c["badge"] for c in card["cells"]][:4] == ["@L2", "INVALID", "not run", "@L2"]
    assert card["cells"][0]["tau"] == 3.0 and card["cells"][0]["per_request_tps_p50"] == 5.0
    assert {c["badge"] for c in scorecard.scorecard(r)["cells"][3:]} == {"not graded"}
    assert scorecard.gate_badge({"verdict": "rejected", "level": "L1"}, {})[0] == "INVALID"
    assert scorecard.gate_badge({"verdict": "passed", "level": "L0"}, {})[0] == "not graded"
    assert scorecard.gate_badge({"verdict": "passed", "level": "L3", "engine_version": "v2"},
                                {"engine_version": "v1"})[0] == "not graded"  # a gate for another configuration
    assert run.main(["scorecard", str(r), "--gate", str(tmp_path / "gate")]) == 0
    out = capsys.readouterr().out
    assert out.count("@L2") == len(names) - 2 and "INVALID (2 requests failed)" in out


def test_rsi_objective_is_the_weighted_geomean_only_when_every_gate_holds(tmp_path):
    import math

    from evals.infer_bench import scorecard
    heads = scorecard.headline()
    l2, l1 = {"verdict": "passed", "level": "L2"}, {"verdict": "passed", "level": "L1"}
    cand = headline_run(tmp_path / "cand")
    r = scorecard.rsi(cand, l2)
    values, weights = [10.0 * (k + 1) for k in range(len(heads))], [c["weight"] for c in heads]
    expect = math.exp(sum(w * math.log(v) for v, w in zip(values, weights)) / sum(weights))
    assert r["valid"] and r["objective_kind"] == "geomean_tps" and r["objective"] == pytest.approx(expect, rel=1e-4)
    base = headline_run(tmp_path / "base", steady={c["cell"]: 5.0 * (k + 1) for k, c in enumerate(heads)})
    r = scorecard.rsi(cand, l2, baseline=base)
    assert r["objective_kind"] == "geomean_ratio" and r["objective"] == pytest.approx(2.0)
    assert all(c["ratio"] == 2.0 for c in r["cells"])

    assert scorecard.rsi(cand, l1)["objective"] is None and "not L2" in scorecard.rsi(cand, l1)["reasons"][0]
    assert scorecard.rsi(cand, None)["objective"] is None
    assert scorecard.rsi(headline_run(tmp_path / "pub", split="public"), l2)["objective"] is None
    broken = scorecard.rsi(headline_run(tmp_path / "bad", invalid=(heads[4]["cell"],)), l2)
    assert broken["objective"] is None and broken["reasons"] == [f"{heads[4]['cell']}: 2 requests failed"]
    assert scorecard.rsi(cand, l2, baseline=headline_run(tmp_path / "pubbase", split="public"))["objective"] is None

    (tmp_path / "gate.json").write_text(json.dumps(l2))
    assert run.main(["rsi", str(cand), "--gate", str(tmp_path / "gate.json")]) == 0
    written = json.loads((cand / "rsi.json").read_text())
    assert written["valid"] and written["gate"]["badge"] == "@L2" and written["split"] == "hidden"
