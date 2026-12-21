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
        (cell / "cell.json").write_text(json.dumps({"cell": name, "corpus": name.split("-")[0], "steady_tps": steady,
                                                    "per_request_tps_p50": steady, "spec": None, "invalid": None}))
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

    out = tmp_path / "run"
    assert run.main(["run", "--url", server, "--corpus", f"recorded:{replay}", "--dispatch", "sessions:2/1",
                     "--duration", "2", "--engine", "hibana", "--out", str(out)]) == 0
    cell = json.loads((out / "cells/recorded-replay-replay-sessions2x1/cell.json").read_text())
    assert cell["sessions"] == 2 and cell["requests"] > 0 and cell["invalid"] is None
    assert cell["spec"]["accept_length"] == pytest.approx(4.0)


def quality(delta, ci, p, wins=0, losses=0, n=4000):
    return {"kind": "binary", "n": n, "delta": delta, "ci95": list(ci), "p": p, "wins": wins, "losses": losses}


def comparison(cells, pooled, speed=1.3):
    return {"cells": [{"cell": f"{c}-short-closed4", "steady_ratio": speed, "request_ratio": speed, "invalid": False,
                       "quality": q} for c, q in cells.items()], "pooled": pooled}


def judged(cells, pooled, speed=1.3, want=("gsm8k",), level="L2"):
    from evals.infer_bench import gate
    return gate.verdict(comparison(cells, pooled, speed), level, list(want), {f"{c}-short-closed4": c for c in cells})


def test_gate_verdict_lossless_passed_and_rejected():
    same = quality(0.0, (-0.6, 0.6), 1.0)
    r = judged({"gsm8k": same}, same, speed=1.0)  # a lossless change needs no speed gain
    assert r["verdict"] == "lossless" and r["floor"] == pytest.approx(0.69, abs=0.01) and not r["close"]
    small = quality(-0.4, (-0.9, 0.1), 0.3, wins=10, losses=26)  # not significant, but more changed than the floor allows
    assert judged({"gsm8k": small}, small)["verdict"] == "passed@L2"
    worse = quality(-3.0, (-5.0, -1.0), 0.01, wins=1, losses=12)
    r = judged({"gsm8k": small, "humaneval": worse}, small, want=("gsm8k", "humaneval"))
    assert r["verdict"] == "rejected" and "humaneval-short-closed4" in r["reasons"][0]
    r = judged({"gsm8k": small}, quality(-2.5, (-5.5, 0.5), 0.08, wins=2, losses=6))  # not significant, too large
    assert r["verdict"] == "rejected" and "exceeds 2.0" in r["reasons"][0]
    better = quality(1.5, (0.2, 2.8), 0.02, wins=9, losses=1)  # differs, so not lossless: it must pay for itself
    r = judged({"gsm8k": better}, better, speed=1.08)
    assert r["verdict"] == "rejected" and "speed" in r["reasons"][0]


def test_gate_escalates_while_close_and_stops_at_a_decisive_level(tmp_path, monkeypatch, capsys):
    from evals.infer_bench import gate
    wide = {"verdict": "passed@L1", "reasons": [], "speed": 1.3, "floor": 1.6, "missing": [], "close": True}
    outcomes = {"L1": wide, "L2": {**wide, "verdict": "passed@L2", "floor": 0.6, "close": False}}
    ran = []
    monkeypatch.setattr(gate, "live_level", lambda args, level, store: (ran.append(level), tmp_path, tmp_path, {})[1:])
    monkeypatch.setattr(gate, "judge", lambda b, c, level, *a: ({}, {"level": level, **outcomes[level]}))
    args = ["gate", "--url", "u", "--candidate-url", "v", "--base-version", "main", "--out", str(tmp_path / "g")]
    assert run.main(args) == 0
    assert ran == ["L1", "L2"] and json.loads((tmp_path / "g/gate.json").read_text())["verdict"] == "passed@L2"
    outcomes["L1"] = {**wide, "verdict": "rejected", "close": False}
    ran.clear()
    run.main(args)
    assert ran == ["L1"]  # a rejection is decisive
    assert gate.close("passed@L1", quality(-0.5, (-1.6, 0.6), 0.4)) and not gate.close("rejected", quality(-3, (-5, -1), 0.01))
    assert not gate.close("lossless", quality(0.0, (-0.8, 0.8), 1.0))


def test_gate_adds_the_methods_tasks_and_does_not_pass_without_them(monkeypatch):
    from evals.infer_bench import gate
    assert {"ruler", "mrcr", "longproc"} <= set(gate.expected("L1", "kv-cache"))
    assert "math500" in gate.expected("L2", "relaxed-acceptance")
    monkeypatch.setattr(gate, "missing_data", lambda c, contexts: "data missing" if c == "gpqa" else None)
    overrides, skipped = gate.plan("L1", "weight-quant")
    assert overrides["corpus"] == ("gsm8k", "humaneval", "mgsm", "ruler", "mmlupro") and skipped == {"gpqa": "data missing"}
    assert overrides["requests"]["gsm8k"] == 300 and overrides["requests"]["mmlupro"] == gate.REQUIRED_REQUESTS["mmlupro"]
    ok = quality(0.0, (-0.5, 0.5), 1.0)
    r = gate.verdict(comparison({"mmlupro": ok}, ok), "L1", ["mmlupro", "gpqa"], {"mmlupro-short-closed4": "mmlupro"},
                     skipped=skipped)
    assert r["verdict"] == "incomplete" and r["missing"] == ["gpqa"] and "gpqa (data missing)" in r["reasons"][-1]


def test_baselines_are_found_by_spec_hash_only(server, tmp_path):
    from evals.infer_bench import baselines
    store = tmp_path / "store"
    common = ["run", "--url", server, "--preset", "smoke", "--engine", "hibana", "--baselines", str(store)]
    assert run.main([*common, "--engine-version", "main", "--save-baseline", "--out", str(tmp_path / "base")]) == 0
    assert run.main([*common, "--engine-version", "cand", "--out", str(tmp_path / "cand")]) == 0
    stored = baselines.base_for(store, tmp_path / "cand")
    assert json.loads((stored / "run.json").read_text())["engine_version"] == "main"
    assert run.main(["compare", str(tmp_path / "cand"), "--baselines", str(store)]) == 0
    assert run.main([*common, "--engine-version", "cand", "--sampling", "1.0,0.95,20", "--out", str(tmp_path / "other")]) == 0
    with pytest.raises(SystemExit, match="no baseline of spec"):  # another spec hash: never reused
        baselines.base_for(store, tmp_path / "other")
    (tmp_path / "other/cells/chat-short-closed1/cell.json").unlink()
    with pytest.raises(SystemExit, match="unfinished"):
        baselines.save(store, tmp_path / "other")
