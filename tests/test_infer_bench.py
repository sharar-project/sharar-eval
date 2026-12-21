import json
import threading
import time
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

    out = tmp_path / "run"
    assert run.main(["run", "--url", server, "--corpus", f"recorded:{replay}", "--dispatch", "sessions:2/1",
                     "--duration", "2", "--engine", "hibana", "--out", str(out)]) == 0
    cell = json.loads((out / "cells/recorded-replay-replay-sessions2x1/cell.json").read_text())
    assert cell["sessions"] == 2 and cell["requests"] > 0 and cell["invalid"] is None
    assert cell["spec"]["accept_length"] == pytest.approx(4.0)


# vLLM's /metrics as v0.35.0 writes it: two engine cores, each with its own label set
VLLM_METRICS = """# HELP vllm:spec_decode_num_drafts_total Number of spec decoding drafts.
# TYPE vllm:spec_decode_num_drafts_total counter
vllm:spec_decode_num_drafts_total{engine="0",model_name="m"} 60.0
vllm:spec_decode_num_drafts_total{engine="1",model_name="m"} 40.0
vllm:spec_decode_num_draft_tokens_total{engine="0",model_name="m"} 180.0
vllm:spec_decode_num_draft_tokens_total{engine="1",model_name="m"} 120.0
vllm:spec_decode_num_accepted_tokens_total{engine="0",model_name="m"} 90.0
vllm:spec_decode_num_accepted_tokens_total{engine="1",model_name="m"} 60.0
vllm:spec_decode_num_accepted_tokens_per_pos_total{engine="0",model_name="m",position="0"} 50.0
vllm:spec_decode_num_accepted_tokens_created{engine="0",model_name="m"} 1.7e9
"""


def test_speculation_adapters_give_tau_in_one_shape():
    from evals.infer_bench import speculation
    v = speculation.parse_vllm(VLLM_METRICS)
    assert v == {"proposed": 300, "accepted": 150, "emitted": 250, "req_rounds": 100}  # per_pos and _created not summed
    before = {"proposed": 0, "accepted": 0, "emitted": 0, "req_rounds": 0}
    assert speculation.cell("vllm", before, v)["accept_length"] == pytest.approx(2.5)  # 1 + accepted / drafts
    assert speculation.parse_vllm("vllm:num_requests_running 0\n") is None  # speculation off

    # SGLang's final chunk with return_spec_tokens_details; llama.cpp's final chunk timings
    sglang = {"sglext": {"spec_tokens_details": {"spec_accept_rate": 0.5, "spec_accept_length": 3.0,
                                                 "spec_num_correct_drafts": 20, "spec_num_proposed_drafts": 40,
                                                 "spec_verify_ct": 10}}}
    llama = {"timings": {"prompt_n": 12, "predicted_n": 30, "predicted_ms": 300.0, "draft_n": 32, "draft_n_accepted": 20}}
    s = speculation.cell("sglang", None, None, [sglang, sglang, {"sglext": {}}])
    assert s["accept_length"] == pytest.approx(3.0) and s["requests"] == 2 and s["accept_rate"] == pytest.approx(0.5)
    ll = speculation.cell("llama.cpp", None, None, [llama])
    assert ll["accept_length"] == pytest.approx(3.0) and ll["accept_rate"] == pytest.approx(20 / 32)  # 30 over 10 rounds
    assert speculation.cell("llama.cpp", None, None, [{"timings": {"predicted_n": 30}}]) is None  # no draft: not exposed
    assert speculation.request_fields("sglang") == {"return_spec_tokens_details": True}


def test_power_sampler_integrates_energy_and_falls_back_to_system_memory(tmp_path):
    import sys

    from evals.infer_bench import power
    assert power.parse_nvidia("4.00, [N/A]\n") == (4.0, None)  # a GB10: unified memory is not reported
    assert power.parse_tegrastats("RAM 2448/7764MB (lfb 1x4MB) CPU [5%@1420] VDD_IN 5136mW/5136mW") == (5.136, 2448.0)
    assert power.parse_powermetrics("Combined Power (CPU + GPU + ANE): 1234 mW") == (1.234, None)
    (tmp_path / "meminfo").write_text("MemTotal:       131072000 kB\nMemFree: 1 kB\nMemAvailable:   65536000 kB\n")
    (tmp_path / "42").mkdir()
    (tmp_path / "42" / "status").write_text("Name:\tengine\nVmRSS:\t  2097152 kB\n")
    fake = ("fake-smi", [sys.executable, "-c", "import time\nfor _ in range(8):\n print('100.0, [N/A]', flush=True)\n"
                                               " time.sleep(0.05)"], power.parse_nvidia)
    with power.Sampler(("power", "memory"), pid=42, platform=fake, proc=tmp_path) as s:
        s.process.wait(timeout=10)
        time.sleep(0.05)
    out = s.summary(output_tokens=1000)
    assert out["power_w_mean"] == pytest.approx(100.0)
    assert out["energy_j"] == pytest.approx(100.0 * (s.power[-1][0] - s.power[0][0]), rel=1e-3)
    assert out["tok_per_j"] == pytest.approx(1000 / out["energy_j"], rel=1e-3)
    assert out["memory_source"] == "system" and out["peak_memory_mb"] == pytest.approx(64000.0)
    assert out["peak_rss_mb"] == pytest.approx(2048.0)


def test_measured_run_reports_power_per_cell_and_pairs_with_an_unmeasured_run(server, tmp_path, monkeypatch):
    import sys

    from evals.infer_bench import power
    fake = ("fake-smi", [sys.executable, "-c", "import time\nwhile True:\n print('50.0, 1024', flush=True)\n"
                                               " time.sleep(0.02)"], power.parse_nvidia)
    monkeypatch.setattr(power, "source", lambda: fake)
    out = tmp_path / "run"
    args = ["run", "--url", server, "--corpus", "code", "--dispatch", "closed:2", "--engine", "hibana", "--out", str(out),
            "--max-tokens", "300", "--extra", '{"ignore_eos": true}']  # 300 tokens at 1 ms: outlasts the sampler's start
    assert run.main([*args, "--measure", "power,memory"]) == 0
    cell = json.loads((out / "cells/code-short-closed2/cell.json").read_text())
    assert cell["power_w_mean"] == pytest.approx(50.0) and cell["tok_per_j"] > 0
    assert cell["memory_source"] == "fake-smi" and cell["peak_memory_mb"] == 1024.0
    assert run.main(args) == 0  # the same spec hash: measuring changes nothing the engine sees
    with pytest.raises(SystemExit):
        spec.build("smoke", measure=("watts",))


def test_check_reports_the_contract_and_run_records_it(server, tmp_path, monkeypatch, capsys):
    from evals.infer_bench import check
    monkeypatch.setattr(check, "count_tokens", lambda text: len(text.split()))  # the mock counts words
    r = {f["feature"]: f for f in check.run(server, "hibana")["features"]}
    assert {k: v["status"] for k, v in r.items()} == {
        "stream_usage": "pass", "thinking": "unchecked", "seed": "pass", "ignore_eos": "pass", "cache_flush": "pass",
        "cached_tokens": "pass", "logprobs": "pass", "speculation": "pass", "prompt_tokens": "pass"}
    r = {f["feature"]: f for f in check.run(server, "llama.cpp")["features"]}
    assert r["cache_flush"]["status"] == "not exposed" and r["cache_flush"]["fallback"].startswith("a nonce")
    assert r["speculation"]["status"] == "not exposed"  # no timings.draft_n in the reply
    monkeypatch.setattr(check, "count_tokens", lambda text: 2 * len(text.split()))
    assert run.main(["check", "--url", server, "--engine", "hibana"]) == 1
    assert "prompt_tokens  FAIL" in capsys.readouterr().out

    out = tmp_path / "run"
    assert run.main(["run", "--url", server, "--corpus", "chat", "--engine", "hibana", "--out", str(out)]) == 0
    contract = json.loads((out / "run.json").read_text())["contract"]
    assert contract == {"stream_usage": "pass", "cache_flush": "pass", "cached_tokens": "pass", "logprobs": "pass",
                        "speculation": "pass"}


def lp(tokens, tops):
    """Logprob entries as the OpenAI stream carries them: the chosen token and its top alternatives."""
    return [{"token": t, "logprob": top[0][1], "top_logprobs": [{"token": a, "logprob": b} for a, b in top]}
            for t, top in zip(tokens, tops)]


def test_l0_compares_only_while_the_greedy_replies_agree():
    import math

    from evals.infer_bench import l0
    same = [("a", -0.1), ("b", -2.5)]
    base = lp(["a", "a", "a", "x"], [same] * 4)
    # position 1 shifts mass, position 2 picks another token (the last compared), position 3 is past the divergence
    cand = lp(["a", "a", "b", "y"], [same, [("a", -0.5), ("b", -1.0)], [("b", -0.2), ("c", -1.9)], same])
    pos, diverged = l0.positions(base, cand)
    assert diverged == 2 and len(pos) == 3
    assert pos[0] == (pytest.approx(0.0), True) and pos[1][1] and not pos[2][1]
    p = [math.exp(-0.1), math.exp(-2.5)]
    q = [math.exp(-0.5), math.exp(-1.0)]
    want = sum(pi / sum(p) * math.log((pi / sum(p)) / (qi / sum(q))) for pi, qi in zip(p, q))
    assert pos[1][0] == pytest.approx(want)
    # "a" missing from the candidate's top K takes its smallest top-K logprob
    assert pos[2][0] == pytest.approx(l0.kl_topk([{"token": "a", "logprob": -0.1}, {"token": "b", "logprob": -2.5}],
                                                 [{"token": "b", "logprob": -0.2}, {"token": "a", "logprob": -1.9}]))
    r = l0.compare([("code", base, cand), ("chat", base, base)])
    assert r["chat"]["argmax_agree"] == 1.0 and r["chat"]["kl_mean"] == pytest.approx(0.0) and r["chat"]["diverged"] == 0
    assert r["code"]["positions"] == 3 and r["code"]["argmax_agree"] == pytest.approx(2 / 3, abs=1e-4)
    assert r["all"]["items"] == 2 and r["all"]["diverged_at_p50"] == 2


def test_l0_from_runs_pairs_logged_logprobs_or_says_not_exposed(server, tmp_path, capsys):
    out = {}
    for name in ("base", "cand"):
        out[name] = tmp_path / name
        assert run.main(["run", "--url", server, "--corpus", "code", "--logprobs", "3", "--engine", "hibana",
                         "--out", str(out[name])]) == 0
    assert run.main(["l0", "--runs", str(out["base"]), str(out["cand"])]) == 0
    table = capsys.readouterr().out.split("diverged\n")[1]
    assert table.split()[:7] == ["code", "8", "64", "0.0000", "0.000", "100.0%", "0"]  # 8 requests of 8 tokens
    write_run(tmp_path / "plain", "h", {"code-short-closed1": (1.0, numbers(["7"]))})  # logged with no logprobs
    assert run.main(["l0", "--runs", str(tmp_path / "plain"), str(out["cand"])]) == 2
    assert "L0 not exposed" in capsys.readouterr().out
