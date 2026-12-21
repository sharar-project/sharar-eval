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
    assert spec.build("cache").dispatch == ("sessions:0.5x/8", "sessions:1x/8", "sessions:2x/8", "sessions:4x/8")
    assert spec.poisson("poisson:2") == (2.0, spec.POISSON_MAX) and spec.poisson("poisson:0.5/8") == (0.5, 8)
    assert a.digest() != spec.build("smoke", dispatch=("poisson:2",)).digest()
    for bad in ("poisson:0", "poisson:2/0", "poisson:x", "sessions:2/4", "sessions:0x/4", "closed:0"):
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


def write_run(root, spec_hash, cells, run_spec=None):
    """A run directory as `infer-bench run` writes it: run.json, and per cell cell.json and requests.jsonl."""
    (root / "cells").mkdir(parents=True)
    (root / "run.json").write_text(json.dumps({"spec_hash": spec_hash, "engine": "mock", "model": "m",
                                               "spec": run_spec or {"sampling": "greedy"}}))
    for name, (steady, recs) in cells.items():
        cell = root / "cells" / name
        cell.mkdir()
        corpus, context, d = name.rsplit("-", 2)
        dispatch = d.replace("closed", "closed:")
        (cell / "cell.json").write_text(json.dumps({"cell": name, "corpus": corpus, "context": context, "dispatch": dispatch,
                                                    "concurrency": 1, "requests": len(recs), "steady_tps": steady,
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
    assert cell["by_turn"] and cell["recomputed_tokens"] is not None  # the mock reports cached tokens

    sized = tmp_path / "sized"
    assert run.main(["run", "--url", server, "--corpus", f"recorded:{replay}", "--dispatch", "sessions:1x/1",
                     "--cache-tokens", "200", "--duration", "1", "--engine", "hibana", "--out", str(sized)]) == 0
    cell = json.loads((sized / "cells/recorded-replay-replay-sessions1xx1/cell.json").read_text())
    assert cell["sized"]["cache_tokens"] == 200 and cell["sessions"] == max(1, round(200 / cell["sized"]["mean_open_context"]))


def test_poisson_schedule_is_seeded_and_the_cap_bounds_what_is_in_flight(server):
    from evals.infer_bench import openloop
    a = openloop.schedule(4.0, 400, "0:chat-short-poisson4")
    assert a == openloop.schedule(4.0, 400, "0:chat-short-poisson4")  # two runs of a spec send the same schedule
    assert a != openloop.schedule(4.0, 400, "1:chat-short-poisson4")
    assert a[0] == 0 and a == sorted(a) and (a[-1] / 399) == pytest.approx(0.25, rel=0.15)  # mean gap 1 / rate
    # six arrivals at once, at most two in flight: the rest wait for a slot, and their latency counts the wait
    body = {"model": "mock-model", "messages": [{"role": "user", "content": "hi"}], "max_tokens": 60, "ignore_eos": True}
    recs = openloop.send(server, None, [body] * 6, [0.0] * 6, 2)
    assert openloop.peak(recs) == 2 and all(r["scheduled"] == 0.0 for r in recs)
    s = openloop.summarize(recs, 4.0, 2)
    assert s["concurrency"] == 2 and s["late"] >= 3 and s["e2e_p99_s"] > s["e2e_p50_s"] > 0
    assert openloop.peak([{"sent": 0, "done": 1}, {"sent": 1, "done": 2}]) == 1  # a slot freed at t is reused at t


def test_run_dispatches_poisson_cells(server, tmp_path):
    out = tmp_path / "run"
    assert run.main(["run", "--url", server, "--corpus", "chat", "--dispatch", "poisson:40/3", "--requests", "10",
                     "--engine", "hibana", "--out", str(out)]) == 0
    cell = json.loads((out / "cells/chat-short-poisson40x3/cell.json").read_text())
    assert cell["requests"] == 10 and cell["rate"] == 40.0 and 1 <= cell["concurrency"] <= 3
    assert cell["achieved_rate"] > 0 and cell["ttft_p99_s"] is not None and cell["invalid"] is None
    logged = [json.loads(x) for x in (out / "cells/chat-short-poisson40x3/requests.jsonl").read_text().splitlines()]
    from evals.infer_bench import openloop
    assert [r["scheduled"] for r in logged] == openloop.schedule(40.0, 10, "0:chat-short-poisson40x3")
    again = ["run", "--url", server, "--corpus", "chat", "--dispatch", "poisson:40/3", "--requests", "10",
             "--engine", "hibana", "--reference", str(out), "--out", str(tmp_path / "again")]
    assert run.main(again) == 0  # the same replies as the reference: nothing flagged
    cell = json.loads((tmp_path / "again/cells/chat-short-poisson40x3/cell.json").read_text())
    assert cell["reference"] == str(out) and cell["flagged"] == {} and cell["invalid"] is None
    with pytest.raises(SystemExit, match="another spec"):
        run.main([*again[:-1], str(tmp_path / "third"), "--sampling", "1.0,0.95,20"])


def test_model_card_sampling_comes_from_the_config_and_names_the_spec(server, tmp_path):
    from evals.infer_bench import modelcard
    a, b = tmp_path / "a", tmp_path / "b"
    for d, t in ((a, 0.6), (b, 1.0)):
        d.mkdir()
        (d / "generation_config.json").write_text(json.dumps({"temperature": t, "top_p": 0.95, "top_k": 20, "eos_token_id": 1}))
    ca, cb = modelcard.resolve(str(a), None), modelcard.resolve(None, {"model_path": str(b)})  # engine-reported path
    assert spec.sampling(ca["sampling"]) == {"temperature": 0.6, "top_p": 0.95, "top_k": 20}
    assert spec.build("smoke", sampling=ca["sampling"]).digest() != spec.build("smoke", sampling=cb["sampling"]).digest()
    assert modelcard.values({"do_sample": False, "temperature": 0.7}) == {"temperature": 0.0}
    with pytest.raises(SystemExit, match="generation-config"):
        modelcard.resolve(None, {"engine": "vllm"})
    with pytest.raises(SystemExit):
        spec.build("smoke", sampling="model-card")  # unresolved: run resolves it first
    out = tmp_path / "run"
    assert run.main(["run", "--url", server, "--corpus", "chat", "--sampling", "model-card", "--generation-config",
                     str(a / "generation_config.json"), "--engine", "hibana", "--out", str(out)]) == 0
    meta = json.loads((out / "run.json").read_text())
    assert meta["spec"]["sampling"] == ca["sampling"] and meta["generation_config"]["sha256"] == ca["sha256"]
    first = json.loads((out / "cells/chat-short-closed1/requests.jsonl").read_text().splitlines()[0])["request"]
    assert first["temperature"] == 0.6 and first["top_k"] == 20 and "seed" in first


def test_reference_flags_early_and_long_replies_and_high_tau(tmp_path, capsys):
    from evals.infer_bench import reference

    def recs(lengths):
        return [{"index": i, "stream": 0, "item": f"chat:{i}", "sent": i, "done": i + 1, "chunks": [[i + 0.5, 1]],
                 "usage": {"completion_tokens": n}, "text": "fine", "error": None} for i, n in enumerate(lengths)]
    base = [100, 100, 10, 100, 30, 100, 100, 100, 100, 100]
    cand = [20, 401, 2, 100, 100, 100, 100, 100, 100, 100]  # early, long; 10 -> 2 and 30 -> 100 are too small to judge
    assert reference.request_flags(recs(cand), recs(base)) == {0: ["early"], 1: ["long"]}
    write_run(tmp_path / "base", "h", {"chat-short-closed1": (100.0, recs(base))})
    write_run(tmp_path / "cand", "h", {"chat-short-closed1": (100.0, recs(cand))})
    for d, tau in (("base", 3.0), ("cand", 5.0)):
        p = tmp_path / d / "cells/chat-short-closed1/cell.json"
        p.write_text(json.dumps({**json.loads(p.read_text()), "spec": {"accept_length": tau}}))
    cell = json.loads((tmp_path / "cand/cells/chat-short-closed1/cell.json").read_text())
    got = reference.apply(cell, reference.log(tmp_path / "cand/cells/chat-short-closed1"), tmp_path / "base")
    assert got["flagged"] == {"early": 1, "long": 1}
    assert any("2 of 10 replies flagged" in r for r in got["invalid"]) and any(r.startswith("tau 5.00") for r in got["invalid"])
    assert run.main(["report", str(tmp_path / "cand"), "--reference", str(tmp_path / "base")]) == 0
    assert "INVALID" in capsys.readouterr().out
    write_run(tmp_path / "other", "x", {})
    with pytest.raises(SystemExit, match="another spec"):
        run.main(["report", str(tmp_path / "cand"), "--reference", str(tmp_path / "other")])


def test_sessions_are_sized_against_the_cache_and_report_recompute_per_turn():
    from evals.infer_bench import sessions
    assert sessions.parse("sessions:2x/8") == (2.0, 8) and sessions.parse("sessions:32/8") == (32, 8)
    tasks = [{"rows": [{"recorded_prompt_tokens": 900, "target_output_tokens": 100},
                       {"recorded_prompt_tokens": 2900, "target_output_tokens": 100}]},  # mean open 2,000
             {"rows": [{"recorded_prompt_tokens": 3900, "target_output_tokens": 100}]}]  # 4,000; over tasks 3,000
    assert sessions.size(2.0, 300_000, tasks, 8) == (200, 3000.0)
    assert sessions.size(0.01, 300_000, tasks, 8) == (8, 3000.0)  # never fewer than N
    assert sessions.capacity({"engine": "hibana", "kv_pages": 500_000}) == 500_000
    assert sessions.capacity({"max_total_num_tokens": 123}) == 123 and sessions.capacity(None) is None
    # conversation 0: primed at 1,000 tokens, then turns 3 and 4; conversation 1 starts at turn 0
    recs = [{"kind": "agent_prime", "conv": 0, "turn": 2, "t0": 0.0, "prompt_tokens": 1000, "cached_tokens": 0},
            {"kind": "agent_turn", "copy": 0, "turn": 3, "t0": 1.0, "first": 1.5, "prompt_tokens": 1600, "cached_tokens": 1000},
            {"kind": "agent_turn", "copy": 1, "turn": 0, "t0": 2.0, "first": 2.1, "prompt_tokens": 500, "cached_tokens": 0},
            {"kind": "agent_turn", "copy": 0, "turn": 4, "t0": 3.0, "first": 3.4, "prompt_tokens": 2000, "cached_tokens": 600}]
    r = sessions.cache_report(recs)
    # reusable: 1,000 (fully cached) + 0 (a first turn) + 1,600 (600 cached: 1,000 recomputed)
    assert (r["reusable_tokens"], r["recomputed_tokens"], r["recomputed_share"]) == (2600, 1000, round(1000 / 2600, 4))
    assert list(r["by_turn"]) == ["0", "1-3", "4-7"] and r["by_turn"]["4-7"]["ttft_p50_s"] == pytest.approx(0.4)
    assert sessions.cache_report([{**x, "cached_tokens": None} for x in recs])["recomputed_tokens"] is None


def test_pressure_pairs_loaded_cells_with_closed1_item_by_item(tmp_path, capsys):
    from evals.infer_bench import pressure
    write_run(tmp_path / "p", "h", {"gsm8k-short-closed1": (10.0, numbers(["7"] * 60)),
                                    "gsm8k-short-closed64": (300.0, numbers(["7"] * 40 + ["8"] * 20)),
                                    "humaneval-short-closed64": (300.0, [])})  # no closed:1 cell: not paired
    r = pressure.pressure(tmp_path / "p")
    assert [(p["unloaded"], p["loaded"]) for p in r["pairs"]] == [("gsm8k-short-closed1", "gsm8k-short-closed64")]
    assert r["pairs"][0]["quality"]["losses"] == 20 and r["verdict"] == "worse under load"
    write_run(tmp_path / "loaded", "h2", {"gsm8k-short-closed64": (300.0, numbers(["7"] * 59 + ["8"]))})
    assert pressure.pressure(tmp_path / "p", tmp_path / "loaded")["verdict"] == "not worse under load"
    write_run(tmp_path / "sampled", "h3", {"gsm8k-short-closed64": (300.0, numbers(["7"] * 60))}, {"sampling": "1.0,0.95,20"})
    with pytest.raises(SystemExit, match="sampling"):
        pressure.pressure(tmp_path / "p", tmp_path / "sampled")
    assert run.main(["pressure", str(tmp_path / "p")]) == 0
    assert "verdict: worse under load" in capsys.readouterr().out
