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

    out = tmp_path / "run"
    assert run.main(["run", "--url", server, "--corpus", f"recorded:{replay}", "--dispatch", "sessions:2/1",
                     "--duration", "2", "--engine", "hibana", "--out", str(out)]) == 0
    cell = json.loads((out / "cells/recorded-replay-replay-sessions2x1/cell.json").read_text())
    assert cell["sessions"] == 2 and cell["requests"] > 0 and cell["invalid"] is None
    assert cell["spec"]["accept_length"] == pytest.approx(4.0)


def test_mrcr_grade_needs_the_code_first_then_scores_the_rest_by_similarity():
    from evals.infer_bench import grade
    g = {"kind": "mrcr", "prefix": "aYoo", "answer": "aYooThe second poem about tapirs", "group": "2needle"}
    assert grade.score(g, "The second poem about tapirs") == 0.0  # no code: 0 however close the text
    assert grade.score(g, " aYooThe second poem about tapirs") == 0.0  # MRCR's rule is startswith, no stripping
    assert grade.score(g, "aYooThe second poem about tapirs") == 100.0
    assert 50.0 < grade.score(g, "aYooThe first poem about tapirs") < 100.0


def test_mrcr_items_are_bucketed_by_tokens_and_sent_as_their_own_conversation():
    from evals.infer_bench import longctx

    def row(n_needles, words):
        prompt = [{"role": "user", "content": "w " * (words - 10)}, {"role": "assistant", "content": "w " * 5},
                  {"role": "user", "content": "Prepend ab12 to the 2nd poem about tapirs."}]
        return {"prompt": json.dumps(prompt), "answer": "ab12 w w w", "random_string_to_prepend": "ab12",
                "n_needles": n_needles, "n_chars": 4 * words}

    rows = [("a", row(2, 9000)), ("b", row(2, 12000)), ("c", row(4, 10000)), ("d", row(8, 16370)), ("e", row(8, 8000))]
    count = lambda texts: sum(len(t.split()) for t in texts)  # noqa: E731  one token a word
    got = longctx.mrcr_bucket(rows, 16384, count)
    # (8192, 16384]: e is in the bin below; the needle counts in turn
    assert [x["id"] for x in got] == ["a", "c", "d", "b"]
    assert got[0]["grade"] == {"kind": "mrcr", "prefix": "ab12", "answer": "ab12 w w w", "group": "2needle"}
    item = longctx.tagged(got[0], "[request t-0]")
    b = run.body(spec.build(None, corpus=("mrcr",)), "m", item)
    assert [m["role"] for m in b["messages"]] == ["user", "assistant", "user"]
    assert b["messages"][0]["content"].startswith("[request t-0] w ") and got[0]["messages"][0]["content"].startswith("w ")
    assert run.cells(spec.build(None, corpus=("mrcr", "longproc"), context=("16k",))) == [
        ("mrcr", "16k", "closed:1"), ("longproc", "out0.5k", "closed:1"), ("longproc", "out2k", "closed:1"),
        ("longproc", "out8k", "closed:1")]  # longproc takes its own output levels when none is asked for


def test_longproc_graders_follow_their_task_rules():
    from evals.infer_bench import longctx
    ref = "name\tprice\nThe Red Mug\t$4.00\nBlue Cup\t$3.50\nGreen Jar\t$9.00"
    assert longctx.longproc_score("html_to_tsv", f"```tsv\n{ref}\n```", ref) == 100.0
    shuffled = "Name\tPrice\nGreen jar\t$9.00\nred mug\t4.00\nBlue Cup\t$3.50"  # any order; case, articles, punctuation
    assert longctx.longproc_score("html_to_tsv", f"Sure:\n```tsv\n{shuffled}\n```", ref) == 100.0
    wrong = "name\tprice\nRed Mug\t$4.00\nBlue Cup\t$3.99"  # 1 of 2 predicted right, 1 of 3 found: F1 0.4
    assert longctx.longproc_score("html_to_tsv", wrong, ref) == pytest.approx(40.0)
    assert longctx.longproc_score("html_to_tsv", "name\nRed Mug\nBlue Cup", ref) == 0.0  # columns differ
    route = "From A, take a bus to B.\nFrom B, take a train to C."
    assert longctx.longproc_score("path_traversal", f"Thinking...\n<Route>\n{route}\n</Route>", route) == 100.0
    assert longctx.longproc_score("path_traversal", route, route) == 0.0  # no tags: not extracted
    assert longctx.longproc_score("path_traversal", f"<Route>{route.replace('C.', 'D.')}</Route>", route) == 0.0
    trace = "Leon's belief:\n- Step 0: {Leon location: playroom; Leon's belief on fuse: the rack}\nFinal Answer: rack"
    assert longctx.longproc_score("tom_tracking", trace.replace("the rack", "Rack."), trace) == 100.0
    assert longctx.longproc_score("tom_tracking", trace.replace("rack}", "shelf}"), trace) == 0.0


def test_longproc_references_score_full_marks_on_the_pinned_set():
    from evals import datasets
    from evals.infer_bench import longctx
    if not all((datasets.ROOT / f"longproc/{t}_0.5k.parquet").is_file() for t in longctx.LONGPROC_TASKS):
        pytest.skip("LongProc is not fetched (sharar-eval datasets fetch)")
    rows = longctx.longproc_rows("out0.5k")
    wrap = {"html_to_tsv": "```tsv\n{}\n```", "path_traversal": "<Route>\n{}\n</Route>", "tom_tracking": "{}"}
    assert len(rows) == 500 and {r["max_tokens"] for r in rows} == {1024}
    for r in rows:
        g = r["grade"]
        assert longctx.longproc_score(g["task"], wrap[g["task"]].format(g["reference"]), g["reference"]) == 100.0, r["id"]
