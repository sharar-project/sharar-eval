import hashlib
import json
import sys
import threading
import time
from http.server import ThreadingHTTPServer
from pathlib import Path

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
    # "all" sends every item of a cell's pool once, whatever its size at that context (L3's MRCR and LongProc)
    from evals.infer_bench import corpora
    every = spec.build("smoke", requests=run.counts("code=all,chat=3"))
    assert spec.requests(every, "code", 4) is None and spec.requests(every, "chat", 4) == 3
    assert len(corpora.items("code", "short", None, "t")) == len(corpora.SHORT["code"][0])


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
    assert cell["prefill_tps"] > 0 and cell["decode_tps"] > 0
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
    manifest = json.loads((replay / "manifest-arm64.json").read_text())
    assert manifest["serving"][0]["upstream"] == server and manifest["serving"][0]["models"] == ["mock-model"]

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


def test_every_grade_kind_scores_the_reply_and_drops_the_thinking():
    from evals.infer_bench import grade
    mbpp = {"kind": "mbpp", "setup": "", "test": "assert add(2, 3) == 5"}
    assert grade.score(mbpp, "```python\ndef add(a, b):\n    return a + b\n```") is True
    assert grade.score(mbpp, "```python\ndef add(a, b):\n    return a - b\n```") is False
    assert grade.score({"kind": "choice", "gold": "C"}, "It is the third.\nAnswer: C") is True
    assert grade.score({"kind": "choice", "gold": "C"}, "Answer: (B)") is False
    ifeval = {"kind": "ifeval", "prompt": "Say hi without commas.", "instruction_id_list": ["punctuation:no_comma"],
              "kwargs": [{}]}
    assert grade.score(ifeval, "hi there") is True and grade.score(ifeval, "hi, there") is False
    chrf = {"kind": "chrf", "target": "Der Hund schläft im Garten."}
    assert grade.score(chrf, " Der Hund schläft im Garten. ") == pytest.approx(100.0)
    assert 0 < grade.score(chrf, "Der Hund schläft.") < 100
    assert grade.score({"kind": "math", "gold": "\\frac{1}{2}"}, "so \\boxed{\\dfrac12}") is True
    assert grade.score({"kind": "math", "gold": "(3,\\frac{\\pi}{2})"}, "\\boxed{(3, \\frac{\\pi}{2})}") is True
    assert grade.score({"kind": "math", "gold": "5"}, "the answer is 5") is False  # no boxed answer
    tools = {"kind": "toolcall", "tools": {"bash": ["command"]}}
    call = {"text": "", "finish": "tool_calls", "tool_calls": [{"name": "bash", "arguments": '{"command": "ls"}'}]}
    assert grade.score(tools, "", call) is True
    for bad in ({**call, "tool_calls": [{"name": "bash", "arguments": '{"cmd": "ls"}'}]},   # a required parameter missing
                {**call, "tool_calls": [{"name": "shell", "arguments": '{"command": "ls"}'}]},  # not offered
                {**call, "tool_calls": [{"name": "bash", "arguments": '{"command": '}]},       # not JSON
                {**call, "finish": "stop"},                                                     # finish disagrees
                {"text": '<tool_call>{"name": "bash"}</tool_call>', "finish": "stop"}):          # written, not called
        assert grade.score(tools, bad["text"], bad) is False
    # the reply only: thinking left in the text is dropped, a reply capped inside its thinking is empty (wrong)
    on = {"chat_template_kwargs": {"enable_thinking": True}}
    assert grade.reply({"text": "Answer: 8</think>\n\nAnswer: 7", "request": on}) == "Answer: 7"
    assert grade.reply({"text": "Answer: 7 and still thinking", "reasoning": "", "finish": "length", "request": on}) == ""
    assert grade.reply({"text": "Answer: 7", "reasoning": "", "finish": "length", "request": {}}) == "Answer: 7"



def test_one_reply_grades_the_same_every_time(tmp_path):
    from langdetect import detector_factory

    from evals.infer_bench import grade
    lower = {"kind": "ifeval", "prompt": "Ask a question. Your response must be in English, in all lowercase letters.",
             "instruction_id_list": ["change_case:english_lowercase"], "kwargs": [{}]}
    recs = [{"index": i, "item": f"ifeval:{i}", "text": "w0 w1 w2 w3 w4 w5 w6 w7 ", "error": None, "grade": lower}
            for i in range(256)]  # no language to detect: an unseeded or threaded langdetect answers at random
    (tmp_path / "requests.jsonl").write_text("".join(json.dumps(r) + "\n" for r in recs))
    detector_factory._factory = None  # its first use loads the profiles, the step threads raced
    assert len({x["score"] for x in grade.grade_cell(tmp_path)["items"]}) == 1


def test_levels_state_their_power_and_compare_reports_the_observed_one(tmp_path, monkeypatch):
    from evals.infer_bench import corpora, grade
    assert grade.detectable(164) == pytest.approx(4.89, abs=0.01)  # 164 items at d = 5%, detected 80% of the time
    full = {"gsm8k": 1319, "humaneval": 164, "mgsm": 2750, "mbpp": 500, "mmlupro": 1400, "ifeval": 541}
    monkeypatch.setattr(grade, "pool_size", lambda c, split: full.get(c))
    l2 = grade.stated_power(spec.PRESETS["L2"])
    assert l2["n"] == sum(full.values())  # ruler's 0-100 scores are not right/wrong
    assert l2["by_corpus"]["mbpp"] == grade.detectable(500) and l2["detectable"] < 1.0
    # a hidden key shrinks the pools: "all" is the public pool, and no count exceeds it
    public = {c: int(0.8 * n) for c, n in full.items()}
    monkeypatch.setattr(grade, "pool_size", lambda c, split: public.get(c))
    assert grade.stated_power(spec.PRESETS["L2"])["n"] == sum(public.values())
    assert grade.stated_power(spec.PRESETS["L1"])["by_corpus"] == {"gsm8k": grade.detectable(300), "humaneval":
                                                                   grade.detectable(131), "mgsm": grade.detectable(264)}
    assert grade.stated_power(spec.PRESETS["smoke"]) is None
    write_run(tmp_path / "base", "h", {"gsm8k-short-closed4": (100.0, numbers(["7"] * 100))})
    write_run(tmp_path / "cand", "h", {"gsm8k-short-closed4": (100.0, numbers(["7"] * 96 + ["8"] * 4))})
    pooled = grade.compare(tmp_path / "base", tmp_path / "cand")["pooled"]
    assert pooled["discordant"] == pytest.approx(0.04) and pooled["detectable"] == grade.detectable(100, 0.04)
    # an item sent twice (a cycled pool) is one pair, and an index holding another item in each run is none
    one = {"kind": "binary", "items": [{"index": i, "item": f"gsm8k:{k}", "score": True} for i, k in enumerate([0, 1, 0, 1, 2])]}
    other = {"kind": "binary", "items": [{"index": i, "item": f"gsm8k:{k}", "score": False} for i, k in enumerate([0, 1, 0, 1, 3])]}
    assert grade.paired(one, other)["n"] == 2 and grade.paired(one, other)["losses"] == 2
    # chrF++ cells pair by bootstrap, as RULER's
    wmt = lambda hyp: [{"index": i, "item": f"wmt:de_DE:{i}", "text": h, "error": None,
                        "grade": {"kind": "chrf", "target": "Der Hund schläft.", "group": "de_DE"}} for i, h in enumerate(hyp)]
    write_run(tmp_path / "wb", "w", {"wmt-short-closed4": (1.0, wmt(["Der Hund schläft."] * 6))})
    write_run(tmp_path / "wc", "w", {"wmt-short-closed4": (1.0, wmt(["Der Hund schläft."] * 3 + ["Die Katze."] * 3))})
    q = grade.compare(tmp_path / "wb", tmp_path / "wc")["cells"][0]["quality"]
    assert q["kind"] == "score" and q["losses"] == 3 and q["delta"] < -30
    # RULER at 256k leaves room for the template and a 4,096-token answer in a 262,144-token window
    assert corpora.contexts("ruler", ("128k", "256k")) == ["128k", "256k"]
    assert corpora.LENGTHS["256k"] + 4096 < 262144


@pytest.mark.parametrize("corpus,first,count,cap,kind", [
    ("mbpp", "mbpp:11", 500, 768, "mbpp"), ("mmlupro", "mmlupro:2804", 1400, 4096, "choice"), ("gpqa", None, 198, 8192, "choice"),
    ("ifeval", "ifeval:1000", 541, 4096, "ifeval"), ("ifbench", "ifbench:0", 300, 4096, "ifbench"),
    ("wmt", "wmt:de_DE:1", 1000, 1024, "chrf"), ("math500", "math500:test/precalculus/807.json", 500, 16384, "math"),
    ("multilingual", "mgsm:bn:0", 3750, 768, None), ("toolcall", "toolcall:task_meeting_council_budget:0000", 168, 4096, "toolcall"),
    ("mmlupro-sampled", "mmlupro:2804", 1400, 16384, "choice"), ("gpqa-sampled", None, 198, 16384, "choice")])
def test_graded_corpora_have_the_items_caps_and_grading_of_their_own_eval(corpus, first, count, cap, kind):
    from evals.infer_bench import corpora
    try:
        rows = corpora.graded_rows(corpus)
    except SystemExit as exc:
        assert "sharar-eval datasets fetch" in str(exc)
        pytest.skip(f"{corpus}: dataset not on this machine")
    assert len(rows) == count and rows[0]["max_tokens"] == cap and len({r["id"] for r in rows}) == count
    assert first is None or rows[0]["id"] == first
    assert (rows[0].get("grade") or {}).get("kind") == kind
    tagged = corpora.items(corpus, "short", 2, "t")
    assert all("[request t-" in json.dumps(it.get("messages") or it["content"])[:400] for it in tagged)
    if corpus == "multilingual":
        assert [r["id"].split(":")[0] for r in rows[:4]] == ["mgsm", "wmt", "mgsm", "wmt"]
    if corpus == "toolcall":
        assert rows[0]["tools"] and rows[0]["grade"]["tools"] == {"bash": ["command"]}


def test_thinking_follows_the_corpus_unless_given_and_tool_calls_are_logged_and_graded(server, tmp_path):
    from evals.infer_bench import corpora, grade
    try:
        corpora.graded_rows("math500"), corpora.graded_rows("toolcall")
    except SystemExit:
        pytest.skip("math500 or the agentperf replay is not on this machine")
    out = tmp_path / "run"
    assert run.main(["run", "--url", server, "--corpus", "math500,toolcall", "--requests", "4", "--engine", "hibana",
                     "--out", str(out)]) == 0
    cells = {c: json.loads((out / "cells" / c / "cell.json").read_text()) for c in ("math500-short-closed1", "toolcall-short-closed1")}
    assert cells["math500-short-closed1"]["thinking"] == "on" and cells["toolcall-short-closed1"]["thinking"] == "off"
    logged = [json.loads(x) for x in (out / "cells/toolcall-short-closed1/requests.jsonl").read_text().splitlines()]
    assert all("tools" not in r["request"] for r in logged)
    called = [r for r in logged if r.get("tool_calls")]
    assert called and called[0]["tool_calls"] == [{"name": "bash", "arguments": '{"command": "ls"}'}]
    g = grade.grade_run(out)["toolcall-short-closed1"]
    assert [x["score"] for x in g["items"]] == [bool(r.get("tool_calls")) for r in logged]
    off = tmp_path / "off"  # --thinking overrides every corpus's own
    assert run.main(["run", "--url", server, "--corpus", "math500", "--requests", "2", "--thinking", "off",
                     "--engine", "hibana", "--out", str(off)]) == 0
    assert json.loads((off / "cells/math500-short-closed1/cell.json").read_text())["thinking"] == "off"
def test_mrcr_grade_needs_the_code_first_then_scores_the_rest_by_similarity():
    from evals.infer_bench import grade
    g = {"kind": "mrcr", "prefix": "aYoo", "answer": "aYooThe second poem about tapirs", "group": "2needle"}
    assert grade.score(g, "The second poem about tapirs") == 0.0  # no code: 0 however close the text
    assert grade.score(g, " aYooThe second poem about tapirs") == 0.0  # MRCR's rule is startswith, no stripping
    assert grade.score(g, "aYooThe second poem about tapirs") == 100.0
    assert 50.0 < grade.score(g, "aYooThe first poem about tapirs") < 100.0


def test_mrcr_items_are_bucketed_by_tokens_and_sent_as_their_own_conversation():
    from evals.infer_bench import corpora, longctx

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
    item = corpora.tagged(got[0], "[request t-0]")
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
        for name in ("INFER_BENCH_HIDDEN_KEY", "INFER_BENCH_HIDDEN_KEY_FILE", "INFER_BENCH_HIDDEN_IDS"):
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
    pub_code = {it["id"] for it in corpora.items("code", "short", None, "t")}
    hid_code = {it["id"] for it in corpora.items("code", "short", None, "t", "hidden")}
    assert pub_code and hid_code and not pub_code & hid_code and len(hid_code) > 20
    keyed = spec.build("smoke")
    assert keyed.split_key == hidden.fingerprint(b"release-1") and "release-1" not in json.dumps(keyed.as_dict())
    assert len({public.digest(), keyed.digest(), spec.build("smoke", split="hidden").digest()}) == 3
    assert spec.build("rsi").split == "hidden" and spec.build("rsi").cells == spec.build("standard").cells
    no_key.delenv("HIBANA_INFER_BENCH_HIDDEN_KEY")
    (tmp_path / "key").write_text("release-1\n")
    no_key.setenv("SHARAR_INFER_BENCH_HIDDEN_KEY_FILE", str(tmp_path / "key"))
    assert spec.build("smoke").split_key == keyed.split_key  # a key file is the same key
    # the membership file the key writes lets a keyless public run leave out the same items, and only those
    assert hidden.export(hidden.key(), tmp_path / "ids.json", ("code",))["pools"] == 1
    no_key.delenv("SHARAR_INFER_BENCH_HIDDEN_KEY_FILE")
    no_key.setenv("HIBANA_INFER_BENCH_HIDDEN_IDS", str(tmp_path / "ids.json"))
    assert {it["id"] for it in corpora.items("code", "short", None, "t")} == pub_code
    assert spec.build("smoke").split_key == keyed.split_key and spec.build("smoke").digest() == keyed.digest()
    with pytest.raises(SystemExit, match="does not list pool 'chat short'"):
        corpora.items("chat", "short", 4, "t")
    with pytest.raises(SystemExit, match="needs its key"):
        corpora.items("code", "short", 4, "t", "hidden")
    no_key.setenv("HIBANA_INFER_BENCH_HIDDEN_KEY", "release-2")
    with pytest.raises(SystemExit, match="another key"):
        spec.build("smoke")


def test_levels_send_each_item_once_under_a_hidden_key(no_key):
    from evals.infer_bench import corpora
    no_key.setenv("HIBANA_INFER_BENCH_HIDDEN_KEY", "abc")
    ran = 0
    for level in ("L1", "L2", "L3"):
        s = spec.build(level)
        for c in (c for c in s.corpus if c in corpora.GRADED):
            try:
                ids = [it["id"] for it in corpora.items(c, "short", spec.requests(s, c, 4), "t")]
            except SystemExit:
                continue  # dataset not on this machine
            ran += 1
            assert len(ids) == len(set(ids)), f"{level} sends {c} items twice"
    if not ran:
        pytest.skip("no graded dataset on this machine")


def test_toolcall_turns_fall_on_the_side_of_their_agent_task(monkeypatch):
    from evals import agent_replay, datasets
    from evals.infer_bench import graded, hidden
    tasks = [{"task_id": f"task{t}", "rows": [
        {"task_id": f"task{t}", "turn_id": f"task{t}:{i}", "recorded_tool_calls_after": True, "messages": [],
         "tools": [{"function": {"name": "bash"}}]} for i in range(5)]} for t in range(40)]
    monkeypatch.setattr(datasets, "ensure", lambda files: None)
    monkeypatch.setattr(agent_replay, "load_tasks", lambda path: tasks)
    rows, k = graded.toolcall_rows(), b"release-1"
    hidden_tasks = {t["task_id"] for t in hidden.select([{**t, "id": t["task_id"]} for t in tasks], "hidden", k)}
    public_turns = hidden.select(rows, "public", k)
    assert hidden_tasks and public_turns and not {r["grade"]["group"] for r in public_turns} & hidden_tasks
    assert {r["grade"]["group"] for r in hidden.select(rows, "hidden", k)} == hidden_tasks


def test_standard_preset_runs_exactly_the_headline_cells(no_key):
    from evals.infer_bench import corpora, scorecard
    std = spec.build("standard")
    assert [tuple(c.split()) for c in std.cells] == [(c["corpus"], c["context"], c["dispatch"]) for c in scorecard.headline()]
    assert 8 <= len(std.cells) <= 10 and spec.for_corpus(std, "math500").thinking == "on"
    assert spec.for_corpus(std, "code").thinking is None and corpora.thinking("code", None) == "off"
    explicit = spec.build(None, corpus=("code",), cells=("code short closed:1", "agent replay sessions:8/4"))
    assert run.cells(explicit) == [("code", "short", "closed:1"), ("agent", "replay", "sessions:8/4")]
    with pytest.raises(SystemExit):
        run.cells(spec.build(None, corpus=("ruler",), cells=("ruler short closed:1",)))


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
            "prefill_tps": 4 * s, "decode_tps": s / 4,  # their geometric mean is s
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


def test_quick_headline_runs_its_own_cells_and_gates_its_objective_at_l1(tmp_path, no_key):
    from evals.infer_bench import scorecard
    quick = spec.build("quick")
    head = spec.HEADLINES["quick"]
    assert [tuple(c.split()) for c in quick.cells] == [(c["corpus"], c["context"], c["dispatch"]) for c in head["cells"]]
    assert quick.duration == head["duration"] and quick.digest() != spec.build("standard").digest()
    meta = {"spec": quick.as_dict()}  # rsi-quick is the same cells on the hidden split, which needs the key
    assert scorecard.headline_for(meta) is head and scorecard.headline_for({"spec": {}}) is spec.HEADLINE
    assert scorecard.rsi_levels(head) == ("L1", "L2", "L3") and scorecard.rsi_levels(spec.HEADLINE) == ("L2", "L3")

    root = tmp_path / "rq"
    (root / "cells").mkdir(parents=True)
    (root / "run.json").write_text(json.dumps({"spec_hash": "h", "engine": "hibana", "model": "m", "engine_version": "v1",
                                               "spec": {**meta["spec"], "split": "hidden"}}))
    for c in scorecard.headline(head):
        (root / "cells" / c["cell"]).mkdir()
        (root / "cells" / c["cell"] / "cell.json").write_text(json.dumps({"cell": c["cell"], "steady_tps": 10.0, "prefill_tps": 40.0, "decode_tps": 2.5}))
    r = scorecard.rsi(root, {"verdict": "passed", "level": "L1"})
    assert r["valid"] and r["headline"] == head["version"] and r["objective"] == pytest.approx(10.0)
    assert not scorecard.rsi(root, None)["valid"]


def test_a_prefill_decode_cell_scores_the_same_whatever_the_length_of_its_answers():
    from evals.infer_bench import scorecard
    ruler = next(c for c in scorecard.headline() if c["corpus"] == "ruler")
    # 2 s to a first token, then 100 tok/s; the answers run to 11 tokens in one cell and to 201 in the other
    cells = [metrics.summarize([rec(0, 10.0 * k, [[10.0 * k + 2, 1], [10.0 * k + 2 + (n - 1) / 100, n - 1]], n=n) for k in range(3)], 1)
             for n in (11, 201)]
    assert cells[1]["steady_tps"] > 5 * cells[0]["steady_tps"]
    assert scorecard.score(cells[0], ruler) == scorecard.score(cells[1], ruler) == pytest.approx((5 * 100) ** 0.5, abs=0.01)
    assert scorecard.score(cells[0], {}) == cells[0]["steady_tps"]


def test_two_runs_of_a_spec_send_the_same_prompts_where_the_cache_can_be_flushed(server, tmp_path):
    from evals.infer_bench import grade
    def go(name, *more):
        assert run.main(["run", "--url", server, "--preset", "smoke", "--corpus", "chat", "--dispatch", "closed:1",
                         "--out", str(tmp_path / name), *more]) == 0
        return tmp_path / name
    a, b = go("a", "--engine", "hibana"), go("b", "--engine", "hibana")
    assert all(c["same_prompts"] for c in grade.compare(a, b)["cells"])
    c, d = go("c", "--tag", "one"), go("d", "--tag", "two")
    assert not any(x["same_prompts"] for x in grade.compare(c, d)["cells"])
    clock = json.loads((go("e") / "run.json").read_text())["tag"]  # no flush endpoint: a fresh tag, so nothing is cached
    assert clock.isdigit() and clock != json.loads((a / "run.json").read_text())["tag"]


def test_longer_answers_are_measured_in_pairs_and_taken_off_the_speed_gain(tmp_path):
    from evals.infer_bench import gate, grade, length
    def recs(scale):
        return [{**r, "usage": {"completion_tokens": int((100 + 7 * i) * scale)}, "reasoning": "x" * 90, "text": "Answer: 7",
                 "finish": "length" if scale > 1 and i < 3 else "stop"} for i, r in enumerate(numbers(["7"] * 60))]
    write_run(tmp_path / "base", "h", {"gsm8k-short-closed4": (100.0, recs(1))})
    write_run(tmp_path / "cand", "h", {"gsm8k-short-closed4": (125.0, recs(1.2))})  # 1.25x the tok/s, 1.2x the tokens
    cmp = grade.compare(tmp_path / "base", tmp_path / "cand")
    x = cmp["cells"][0]["length"]
    assert x["ratio"] == pytest.approx(1.2, abs=0.01) and length.longer(x) and x["capped"] == [0, 3]
    assert x["thinking"][0] == pytest.approx(x["base"] * 90 / 99)
    assert run.main(["compare", str(tmp_path / "base"), str(tmp_path / "cand")]) == 0
    noisy = [{**r, "usage": {"completion_tokens": 100 + (37 * i) % 50}} for i, r in enumerate(numbers(["7"] * 60))]
    other = [{**r, "usage": {"completion_tokens": 100 + (23 * i) % 50}} for i, r in enumerate(numbers(["7"] * 60))]
    assert not length.longer(length.paired(noisy, other))  # lengths that only scatter are not longer
    q = {"kind": "binary", "delta": -1.0, "p": 0.04, "wins": 9, "losses": 5, "ci95": [-1.5, 0.5], "n": 500}
    c = {**comparison({"gsm8k": q}, q, 1.25), "length": cmp["length"]}
    r = gate.verdict(c, "L2", ["gsm8k"], {"gsm8k-short-closed4": "gsm8k"})
    assert r["speed"] == pytest.approx(1.25) and r["net_speed"] == pytest.approx(1.25 / 1.2, abs=0.01)
    assert r["verdict"] == "rejected" and "x1.250 in tok/s" in r["reasons"][0]
    assert gate.verdict({**c, "length": None}, "L2", ["gsm8k"], {"gsm8k-short-closed4": "gsm8k"})["verdict"] == "passed@L2"


def test_a_variant_corpus_fixes_its_own_mode():
    from evals.infer_bench import corpora, gate, graded
    greedy = spec.build(None, corpus=("gpqa", "gpqa-sampled"), thinking="off")
    s = spec.for_corpus(greedy, "gpqa-sampled")
    b = run.body(s, "m", {"id": "gpqa:1", "content": "q", "max_tokens": 1}, corpora.thinking("gpqa-sampled", s.thinking))
    assert b["temperature"] == 1.0 and "seed" in b and b["chat_template_kwargs"] == {"enable_thinking": True}
    assert spec.for_corpus(greedy, "gpqa") == greedy
    assert set(graded.VARIANTS) <= set(gate.expected("L1", "relaxed-acceptance"))


def test_an_item_may_carry_its_own_repetition_limit():
    table = "".join(f"- Step {k}: (state) {{Ann location: pantry; key location: pantry's shelf; Ann sees key: True}}\n"
                    for k in range(40))  # a correct tom_tracking-style trace: one state per step
    assert metrics.flags(rec(0, 0.0, [[1.0, 1]], text=table)) == ["repetitive"]
    assert metrics.flags(rec(0, 0.0, [[1.0, 1]], text=table, repetitive_ratio=0.02)) == []
    assert metrics.flags(rec(0, 0.0, [[1.0, 1]], text="same step\n" * 400, repetitive_ratio=0.02)) == ["repetitive"]


def test_a_refused_request_is_reported_as_the_engines_admission_limit():
    recs = [rec(0, 0.0, [[1.0, 1], [2.0, 1]]), {**rec(1, 0.0, []), "error": "HTTPError: HTTP Error 429: Too Many Requests"},
            {**rec(1, 0.0, []), "error": "URLError: connection reset"}]
    reasons = metrics.guard(recs)[1]
    assert reasons[0] == "1 requests failed" and "1 requests refused (HTTP 429)" in reasons[1]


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
    # another key's public split holds other items at the same indices: not paired
    write_run(tmp_path / "keyed", "h4", {"gsm8k-short-closed64": (300.0, numbers(["7"] * 60))},
              {"sampling": "greedy", "split_key": "sha256:other"})
    with pytest.raises(SystemExit, match="split_key"):
        pressure.pressure(tmp_path / "p", tmp_path / "keyed")
    assert run.main(["pressure", str(tmp_path / "p")]) == 0
    assert "verdict: worse under load" in capsys.readouterr().out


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
    # the gate's own gate.json badges a scorecard: passed@Lk is a pass at its level
    from evals.infer_bench import scorecard
    assert scorecard.gate_badge(json.loads((tmp_path / "g/gate.json").read_text()), {})[0] == "@L2"
    outcomes["L1"] = {**wide, "verdict": "rejected", "close": False}
    ran.clear()
    run.main(args)
    assert ran == ["L1"]  # a rejection is decisive
    outcomes["L1"] = {**wide, "verdict": "lossless", "close": False}
    ran.clear()
    run.main(args)
    assert ran == ["L1"]
    ran.clear()
    run.main(args + ["--min-level", "L2"])  # an RSI gate: lossless at L1 still runs L2, which rsi needs
    assert ran == ["L1", "L2"] and scorecard.gate_badge(json.loads((tmp_path / "g/gate.json").read_text()), {})[0] == "@L2"
    outcomes["L1"] = {**wide, "verdict": "rejected", "close": False}
    ran.clear()
    run.main(args + ["--min-level", "L2"])
    assert ran == ["L1"]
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


def core_run(root, seconds=2.0, wrong=(), server=None, n=120, edit=None):
    """A finished core run: n numbered questions a task, each taking `seconds`, those in `wrong` answered wrongly."""
    s = spec.build("core")
    cells = {}
    for name in (run.cell_name(*c.split()) for c in s.cells):
        cells[name] = (10.0, [{"index": i, "stream": 0, "item": f"q{i}", "prompt_sha256": f"{name}{i}", "sent": 10.0 * i,
                               "done": 10.0 * i + seconds * (1 + i % 3), "chunks": [[10.0 * i + 1, 5]], "reasoning": "",
                               "text": f"Answer: {8 if i in wrong else 7}", "usage": {"completion_tokens": 50}, "finish": "stop",
                               "error": None, "grade": {"kind": "number", "gold": "7"}} for i in range(n)])
    if edit:
        edit(cells)
    write_run(root, s.digest(), cells, s.as_dict())
    server = server or {"engine": "e", "config": {"profile": "exact"}}
    meta = json.loads((root / "run.json").read_text())
    (root / "run.json").write_text(json.dumps({**meta, "server": server, "server_after": server}))
    return root


def test_the_score_is_the_time_to_the_same_answers_and_only_when_accuracy_holds(tmp_path, no_key):
    from evals.infer_bench import core
    store, ref = tmp_path / "store", core_run(tmp_path / "ref")
    with pytest.raises(SystemExit, match="no reference"):
        core.score(ref, store)
    core.set_anchor([ref], store)
    assert core.score(ref, store)["score"] == 1.0
    fast = core.score(core_run(tmp_path / "fast", 1.0, server={"engine": "e", "config": {"profile": "fast"}}), store)
    assert fast["score"] == pytest.approx(2.0) and fast["settings"] == {"config.profile": ["exact", "fast"]}
    worse = core.score(core_run(tmp_path / "worse", 1.0, wrong=range(0, 120, 20)), store)  # 5 points in every task
    assert worse["verdict"] == "worse" and worse["score"] is None and worse["speedup"]["ratio"] == pytest.approx(2.0)
    long = lambda cells: [recs[0].update(done=recs[0]["done"] + 400) for _, recs in cells.values()]  # noqa: E731
    assert core.score(core_run(tmp_path / "long", edit=long), store)["speedup"]["ratio"] > 0.95  # one answer as long as all others
    few = {"n": 20}  # one wrong answer of twenty in one task: not worse, not shown to hold either
    small = tmp_path / "small"
    core.set_anchor([core_run(tmp_path / "ref20", **few)], small)
    one = lambda cells: next(iter(cells.values()))[1][0].update(text="Answer: 8")  # noqa: E731
    unclear = core.score(core_run(tmp_path / "one", 1.0, edit=one, **few), small)
    assert unclear["verdict"] == "unclear" and unclear["score"] is None
    # two reference runs: their mean time and mark; two of another configuration are refused
    both = tmp_path / "both"
    core.set_anchor([ref, core_run(tmp_path / "ref2", 4.0, wrong=[0])], both)
    mean = core.score(core_run(tmp_path / "mid", 3.0), both)
    assert mean["score"] == 1.0 and mean["tasks"][0]["accuracy"]["delta"] == pytest.approx(100 / 240)
    with pytest.raises(SystemExit, match="not one configuration"):
        core.set_anchor([ref, tmp_path / "fast"], tmp_path / "mixed")


def test_a_reference_run_that_repeats_another_is_no_more_evidence():
    from evals.infer_bench import core
    once = [([True], False)] * 6 + [([True], True)] * 94
    twice = [(refs * 2, c) for refs, c in once]
    assert core.paired(twice) == core.paired(once) and core.paired(once)["p"] == pytest.approx(2 / 64)


def test_the_frontier_keeps_what_no_run_beats_in_speed_accuracy_and_memory(tmp_path, no_key):
    from evals.infer_bench import core
    store, server = tmp_path / "store", lambda gib: {"engine": "e", "ledger_gib": {"weights": gib, "kv_pool": 50.0}}
    make = lambda name, gib, **k: core_run(tmp_path / name, server=server(gib), n=400, **k)  # noqa: E731
    core.set_anchor([make("ref", 16.0)], store)
    runs = [make("fast_big", 32.0, seconds=1.0), make("fast", 20.0, seconds=1.2, wrong=[5]), make("slow_big", 32.0, seconds=1.2, wrong=[5]),
            make("small", 12.0, seconds=2.5, wrong=[5]), make("wrong", 12.0, seconds=0.5, wrong=range(0, 400, 20)), tmp_path / "ref"]
    off = {s["run"].rsplit("/", 1)[1]: s["off"] for s in core.frontier([core.score(r, store) for r in runs])}
    assert [n for n in off if off[n] is None] == ["fast_big", "fast", "ref", "small"]
    assert off["slow_big"].startswith("beaten by fast_big: faster") and off["wrong"] == "accuracy worse"


def test_ways_to_raise_the_score_without_a_faster_engine_do_not(tmp_path, no_key):
    from evals.infer_bench import core
    store, ref = tmp_path / "store", core_run(tmp_path / "ref")
    core.set_anchor([ref], store)
    each = lambda f: lambda cells: [f(r) for _, recs in cells.values() for r in recs]  # noqa: E731
    k = iter(range(100))
    go = lambda **kw: core.score(core_run(tmp_path / f"r{next(k)}", **kw), store)  # noqa: E731
    # reporting ten times the tokens; answering at more length
    assert go(edit=each(lambda r: r["usage"].update(completion_tokens=500)))["score"] == 1.0
    assert go(edit=each(lambda r: r.update(done=r["done"] + 2.0, usage={"completion_tokens": 100})))["score"] < 0.8
    # failing or dropping the slow questions; cutting them short
    slow = lambda r: r["index"] % 3 == 2  # noqa: E731
    assert go(edit=each(lambda r: slow(r) and r.update(error="HTTP 500", done=r["sent"])))["verdict"] == "refused"
    def drop(cells):
        for _, recs in cells.values():
            recs[:] = [r for r in recs if not slow(r)]
    assert go(edit=drop)["verdict"] == "refused"
    assert go(edit=each(lambda r: slow(r) and r.update(text="", done=r["sent"] + 0.1)))["verdict"] == "worse"
    # other prompts than the reference's
    assert go(edit=each(lambda r: r.update(prompt_sha256="easier")))["verdict"] == "refused"
    # leaving a task out, or changing the engine's settings on the way
    assert go(edit=lambda cells: cells.pop(next(iter(cells))))["verdict"] == "refused"
    late = core_run(tmp_path / "late", 1.0)
    meta = json.loads((late / "run.json").read_text())
    (late / "run.json").write_text(json.dumps({**meta, "server_after": {"engine": "e", "config": {"profile": "fast"}}}))
    assert "settings changed" in core.score(late, store)["reasons"][0]
    # an easier reference, or an edited one
    with pytest.raises(SystemExit, match="already names the reference"):
        core.set_anchor([late := core_run(tmp_path / "slowref", 9.0)], store)
    log = ref / "cells/programs-short-closed1/requests.jsonl"
    log.write_text(log.read_text().replace('"done": 2.0', '"done": 90.0'))
    with pytest.raises(SystemExit, match="logs changed"):
        core.score(late, store)


def test_core_runs_end_to_end_and_its_agent_turns_share_a_prefix(server, tmp_path, no_key):
    from evals.infer_bench import core, corpora
    try:
        corpora.items("agent-turns", "short", 1, "t"), corpora.items("mmlupro-sampled", "short", 1, "t"), corpora.items("ruler", "32k", 1, "t")
        corpora.items("programs", "short", 1, "t"), corpora.items("mgsm", "short", 1, "t")
    except SystemExit:
        pytest.skip("a core dataset is not on this machine")
    out, store = tmp_path / "run", tmp_path / "store"
    assert run.main(["run", "--url", server, "--preset", "core", "--engine", "hibana", "--out", str(out)]) == 0
    assert run.main(["anchor", str(out), "--baselines", str(store)]) == 0
    assert run.main(["score", str(out), "--baselines", str(store)]) == 0
    assert json.loads((out / "score.json").read_text())["score"] == 1.0
    cells = run.load_cells(out)
    assert cells["agent-turns-short-closed1"]["cached_share"] > 0.3 and cells["programs-short-closed1"]["cached_share"] == 0


def test_damage_rebuilds_the_replies_and_weighs_them_by_reply(server, tmp_path):
    from evals.infer_bench import damage
    run.main(["run", "--url", server, "--corpus", "mgsm,mmlupro-sampled", "--requests", "3", "--dispatch", "closed:1",
              "--out", str(tmp_path / "x")])
    work = damage.jobs(tmp_path / "x")
    assert [j["thinking"] for j in work] == [False] * 3 + [True] * 3
    assert work[3]["sampling"] == {"temperature": 1.0, "top_p": 0.95, "top_k": 20}
    # one reply strays at half its tokens, two not at all: the interval is over replies, not over ten tokens
    greedy = [{"tokens": 4, "values": [0.0, 1.0, 0.0, 3.0]}, {"tokens": 4, "values": [0.0] * 4}, {"tokens": 2, "values": [0.0] * 2}]
    sampled = [{"tokens": 2, "values": [0.5, -0.5], "outside": 1}] * 3
    cells = list(damage.summarize(work, greedy + sampled).values())
    assert cells[0]["agreement"]["mean"] == pytest.approx(0.8) and cells[0]["regret"]["mean"] == pytest.approx(0.4)
    assert cells[0]["agreement"]["ci95"][0] < 0.55
    assert cells[1]["surprise"]["mean"] == 0 and cells[1]["outside"]["mean"] == pytest.approx(0.5)
    assert damage.judge({"a": cells[0], "b": cells[1]})[0] == "not rejected"  # 0.4 nats, all of it from one reply of three
    every = damage.summarize(work, greedy[:1] * 3 + sampled)
    assert damage.judge(every)[0] == "rejected"
    log = tmp_path / "x" / "cells" / "mgsm-short-closed1" / "requests.jsonl"  # a prompt that is not the item's is refused
    log.write_text(log.read_text().replace('"prompt_sha256": "', '"prompt_sha256": "0', 1))
    with pytest.raises(SystemExit, match="cannot be made again"):
        damage.jobs(tmp_path / "x")


@pytest.fixture
def replay(tmp_path):
    """Two recorded sessions of six turns, for the load sweep."""
    out = tmp_path / "sessions"
    (out / "traces").mkdir(parents=True)
    for t in ("a", "b"):
        rows = [{"turn_id": f"{t}:{i}", "task_id": t, "conversation_idx": i, "recorded_prompt_tokens": 100 * i + 100, "tools": [],
                 "messages": [{"role": "user", "content": f"task {t}"}] + [{"role": "user", "content": "more"}] * i,
                 "target_output_tokens": 8, "simulated_tool_delay_ms_after": 1} for i in range(6)]
        (out / "traces" / f"{t}.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
    (out / "manifest-arm64.json").write_text(json.dumps({"tasks": [{"task_id": t, "trace": f"traces/{t}.jsonl"} for t in "ab"]}))
    return out


def sweep(server, replay, out, *more):
    assert run.main(["run", "--url", server, "--corpus", f"recorded:{replay},code", "--dispatch", "agents:1/4,agents:3/4,closed:1",
                     "--requests", "2", "--engine", "hibana", "--out", str(out), *more]) == 0
    return out


def edit_turns(run_dir, change):
    """Rewrite every load-sweep log of a run with `change(record)` and summarize it again, as another engine's run."""
    from evals.infer_bench import agents
    for path in (run_dir / "cells").glob("*agents*/requests.jsonl"):
        recs = [json.loads(x) for x in path.read_text().splitlines()]
        for r in recs:
            change(r)
        path.write_text("".join(json.dumps(r) + "\n" for r in recs))
        cell = path.with_name("cell.json")
        old = json.loads(cell.read_text())
        cell.write_text(json.dumps({**old, **agents.summarize(recs, old["agents"])}))


def test_the_load_sweep_scores_the_same_turns_in_every_run_and_keeps_every_agent_busy(server, replay, tmp_path):
    from evals.infer_bench import perf
    a, b = sweep(server, replay, tmp_path / "a"), sweep(server, replay, tmp_path / "b")
    logs = [[json.loads(x) for x in (r / "cells/recorded-sessions-replay-agents3x4/requests.jsonl").read_text().splitlines()] for r in (a, b)]
    scored = [[(r["agent"], r["turn"], r["item"]) for r in log if r["scored"]] for log in logs]
    assert scored[0] == scored[1] and len(scored[0]) == 12 and [x[1] for x in scored[0]] == [0, 1, 2, 3] * 3
    last = max(r["sent"] for r in logs[0] if r["scored"])  # no agent stops while another still has scored turns to send
    assert all(max(r["done"] for r in logs[0] if r["agent"] == i) >= last for i in range(3))
    r = perf.perf([b], a)
    assert [p["agents"] for p in r["points"]] == [1, 3] and [x["agents"] for x in r["loads"]] == [1, 3]
    assert r["score"] is None and r["speedup"]["ratio"] > 0 and "no gate given" in r["reasons"][0]
    row = r["runs"][0]["speed"]["rows"][0]
    assert row["text"] == "code short" and row["tokens"] > 0 and row["accept_length"] == pytest.approx(4.0)
    assert "frontier: x" in perf.render(r)


def test_the_frontier_number_follows_the_time_the_same_work_takes(server, replay, tmp_path):
    import shutil

    from evals.infer_bench import perf
    ref = sweep(server, replay, tmp_path / "ref")
    for path in (ref / "cells").glob("*/cell.json"):
        path.write_text(json.dumps({**json.loads(path.read_text()), "engine_memory_gib": 80.0}))

    def set_time(r):  # 10 s to the first token, then 41 tokens in 10 s, as many as recorded
        t = 100.0 * r["turn"]
        r.update(sent=t, chunks=[[t + 10, 60], [t + 20, 60]], done=t + 20, target=40, usage={**r["usage"], "completion_tokens": 41})
    edit_turns(ref, set_time)

    def other(name, change):
        out = tmp_path / name
        shutil.copytree(ref, out)
        edit_turns(out, change)
        return out
    at = lambda run_dir: perf.perf([run_dir], ref)["speedup"]  # noqa: E731
    assert at(other("same", lambda r: None))["ratio"] == pytest.approx(1.0)

    def half(r):
        s = r["sent"]
        r.update(chunks=[[s + 5, 60], [s + 10, 60]], done=s + 10)
    fast = other("fast", half)
    gate = {"verdict": "passed", "level": "L2", "engine_version": "", "model": "mock-model"}
    assert at(fast)["ratio"] == pytest.approx(2.0)
    assert perf.perf([fast], ref, gate)["score"] == pytest.approx(2.0)
    assert perf.perf([fast], ref, {**gate, "verdict": "rejected"})["score"] is None

    # memory is free to spend up to the cap: over it, or not measured, there is no score
    assert perf.perf([fast], ref, gate, cap=80.0)["score"] == pytest.approx(2.0)
    for gib, why in ((100.5, "over the 100 GiB cap"), (None, "memory not measured")):
        path = other(f"held{gib}", half) / "cells/recorded-sessions-replay-agents3x4/cell.json"
        path.write_text(json.dumps({**json.loads(path.read_text()), "engine_memory_gib": gib}))
        r = perf.perf([path.parents[2]], ref, gate, cap=100.0)
        assert r["score"] is None and why in " ".join(r["reasons"])

    # replies half or twice as long at the same pace are the same work, and are shown
    for name, n in (("short", 21), ("long", 81)):
        def length(r):
            t = r["sent"] + 10
            r.update(chunks=[[t, 90], [t + (n - 1) / 4, 90]], done=t + (n - 1) / 4, usage={**r["usage"], "completion_tokens": n})
        r = perf.perf([other(name, length)], ref)
        assert r["speedup"]["ratio"] == pytest.approx(1.0) and r["loads"][0]["length"] == pytest.approx((n - 1) / 40)
    # holding the text back until it is finished raises the decode rate, not the number
    held = other("held", lambda r: r["chunks"][0].__setitem__(0, r["done"] - 0.1))
    r = perf.perf([held], ref)
    assert r["points"][0]["decode_p10"] > 50 and r["points"][0]["agent_tok_s"] == perf.perf([ref])["points"][0]["agent_tok_s"] and r["speedup"]["ratio"] == pytest.approx(1.0)
    # an agent left waiting costs its time even when the others gain a little
    def starve(r):
        s = r["sent"] + (100 if r["agent"] == 0 else -5)
        r.update(chunks=[[s + 10, 60], [s + 20, 60]], done=s + 20)
    assert at(other("starved", starve))["ratio"] < 1.0
    # tokens reported but not sent, and failed turns
    for name, change, why in (("claims", lambda r: r["usage"].update(completion_tokens=500), "characters for"),
                              ("fails", lambda r: r.update(error="HTTP 500"), "turns failed")):
        r = perf.perf([other(name, change)], ref)
        assert r["speedup"] is None and why in r["reasons"][0]
    # two settings, one ahead at each load: the frontier takes both
    one = other("one", lambda r: None)
    shutil.copytree(fast / "cells/recorded-sessions-replay-agents1x4", one / "cells/recorded-sessions-replay-agents1x4", dirs_exist_ok=True)
    three = other("three", lambda r: None)
    shutil.copytree(fast / "cells/recorded-sessions-replay-agents3x4", three / "cells/recorded-sessions-replay-agents3x4", dirs_exist_ok=True)
    r = perf.perf([one, three], ref)
    assert r["speedup"]["ratio"] == pytest.approx(2.0) and at(one)["ratio"] == pytest.approx(2 ** 0.5)
    assert [p["frontier"] for p in r["points"] if p["agents"] == 3] == [False, True]


def test_engine_memory_adds_the_gpu_processes_and_what_the_server_started(tmp_path, monkeypatch):
    from evals.infer_bench import power
    proc = tmp_path / "proc"
    for pid, parent, anon in ((10, 1, 1024), (11, 10, 2048), (12, 11, 1024), (99, 1, 4096)):  # 99 is not the server's
        (proc / str(pid)).mkdir(parents=True)
        (proc / str(pid) / "stat").write_text(f"{pid} (a (b) c) S {parent} 0 0")
        (proc / str(pid) / "status").write_text(f"RssAnon:\t{anon * 1024} kB\nRssFile:\t9999999 kB\nRssShmem:\t0 kB\n")
    (proc / "meminfo").write_text("MemTotal: 100 kB\nMemAvailable: 50 kB\n")
    monkeypatch.setattr(power, "gpu_processes", lambda: {12: 90 * 1024.0})
    for pid, gib in ((10, 94.0), (None, 91.0)):
        with power.Sampler(("memory",), pid, platform=False, proc=proc) as s:
            time.sleep(0.05)
        assert s.summary(None)["engine_memory_gib"] == gib and s.summary(None)["gpu_processes"] == 1


def test_sizes_name_cells_their_corpora_have():
    for size in spec.SIZES:
        plan = run.cells(spec.build(None, size))
        assert len(set(plan)) == len(plan) and {d.split(":")[0] for _, _, d in plan} == {"closed", "agents"}
    for bad in ("agents:4", "agents:0/4", "agents:4/0", "agents:4/3q"):
        with pytest.raises(SystemExit):
            spec.build("smoke", dispatch=(bad,))


def test_claude_code_sessions_are_long_distinct_and_replayed_whole():
    from evals import datasets
    from evals.infer_bench import agents
    if not (datasets.ROOT / datasets.SWE_TRACES_FILE).is_file():
        pytest.skip("Open-SWE-Traces is not on this machine")
    tasks = agents.claude_code()
    assert len({t["repo"] for t in tasks}) == 64
    sp = spec.build(None, "quick")
    for task in tasks:
        assert len(task["rows"]) >= 30 and task["rows"][-1]["recorded_prompt_tokens"] < 250_000
    b = agents.body(sp, "m", tasks[0], tasks[0]["rows"][5], "ns ", "on")
    assert b["messages"][-1]["role"] == "tool" and "ignore_eos" not in b and b["tools"]
    assert any(m.get("reasoning_content") for m in b["messages"]) and b["messages"][0]["content"].startswith("ns ")


def test_ruler_basic_is_one_mix_of_tasks_at_every_length():
    from evals.infer_bench import corpora
    try:
        rows = {c: corpora.pool("ruler-basic", c) for c in ("1k", "4k", "8k")}
    except (SystemExit, ImportError, FileNotFoundError):
        pytest.skip("RULER v2's sets are not on this machine")
    assert all([r["id"] for r in v] == [r["id"] for r in rows["1k"]] for v in rows.values())
    assert {r["grade"]["group"] for r in rows["1k"]} == set(corpora.BASIC_TASKS)


def test_copied_tokens_are_those_a_lookup_names():
    from evals.infer_bench import copying
    old = list(range(100, 160))
    lookup = copying.Lookup()
    lookup.add(old)
    seen = {n: dict(d) for n, d in lookup.seen.items()}
    again, new = lookup.add(old[10:40], keep=False), lookup.add(list(range(500, 530)), keep=False)
    assert (lookup.ids, lookup.seen) == (old, seen)  # a live reply leaves no trace in the conversation
    assert again == [False] * 3 + [True] * 27 and not any(new)  # three tokens are the shortest key
    assert copying.lookup_rounds(new) == [1] * 30 and copying.lookup_rounds(again) == [1, 1, 1, 8, 8, 8, 3]
    # a round is shared by its tokens; the first token is the prefill's; 7 closes the thinking
    r = {"prompt": old, "output": [500, 501, 7, *old[10:40]], "rounds": [2, 15, 15]}
    s = copying.split([r], 7)
    assert s["thinking"] == {"new": {"tokens": 2, "accept_length": 2.0, "ngram_accept_length": 1.0}}
    assert s["rest"]["copied"]["tokens"] == 27 and s["rest"]["copied"]["accept_length"] == 15.0
    assert s["rest"]["copied"]["ngram_accept_length"] == pytest.approx(27 / (3 + 3 / 3), abs=0.01) and copying.split([], 7) is None


def test_a_recorded_session_becomes_a_set_that_is_replayed(server, tmp_path, monkeypatch):
    import gzip

    from evals.infer_bench import copying, gather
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
    m = gather.write_set(out, [(spec, {"end": "reached the length", "seconds": 1, "messages": [{}]})], kind="copied", model="m")
    [s] = gather.load(out)
    assert home not in (out / "sessions.jsonl").read_text() and s["messages"][0]["content"] == "You code."
    assert [(r.get("then"), r.get("tool_seconds")) for r in s["rows"]] == [("tool", 0.5), ("tool", 0.5), (None, None)]
    shares = [r["copied_reply"] for r in s["rows"]]
    assert shares[1] > 0.8 > 0.3 > max(shares[0], shares[2]) and all(0 < r["thinking"] < 0.5 for r in s["rows"])
    assert m["kind"] == "copied" and 0.3 < m["copied"] < 0.8 and m["sessions"][0]["copied_reply"] == m["copied_reply"] and m["sessions"][0]["rewritten_turns"] == 0
    assert s["messages"][2]["reasoning_content"] == "thought 0" and s["messages"][2]["tool_calls"][0]["function"]["name"] == "Bash"
    assert run.main(["run", "--url", server, "--corpus", f"traces:{out}", "--dispatch", "agents:1/2", "--engine", "hibana", "--out", str(tmp_path / "run")]) == 0
    [cell] = [json.loads(p.read_text()) for p in (tmp_path / "run" / "cells").glob("*/cell.json")]
    assert cell["requests"] == 2 and cell["set"] == m["sha256"] and (cell["kind"], cell["copied"]) == ("copied", m["copied"]) and "copying" not in cell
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
    from evals.infer_bench import jail, sandbox
    python = Path(sys.executable).resolve()
    bad = " ".join(sandbox.self_test(NoSandbox(), python))
    for hole in ("reads a file outside", "writes outside", "another port", "given none", "kills a process outside"):
        assert hole in bad
    if jail.abi() < 6:
        pytest.skip("this kernel has no Landlock with network rules")
    assert sandbox.self_test(sandbox.Landlock(), python) == []


def test_the_relay_carries_one_port_into_bubblewrap(server):
    import socket
    import subprocess

    from evals.infer_bench import sandbox
    box, python, port = sandbox.Bubblewrap(), Path(sys.executable).resolve(), int(server.rsplit(":", 1)[1])
    cmd = box.command(Path("/var/tmp"), [], python, port)
    assert "--share-net" not in cmd and "--share-net" in box.command(Path("/var/tmp"), [], python, setup=True)
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        inner = s.getsockname()[1]
    get = f"import sys, urllib.request; print(urllib.request.urlopen('http://127.0.0.1:{inner}/v1/models').status); sys.exit(3)"
    r = subprocess.run([str(python), sandbox.__file__, "--relay", str(inner), box.link(port), "--", str(python), "-c", get], capture_output=True, text=True)
    assert (r.stdout.strip(), r.returncode) == ("200", 3), r.stderr


def test_a_set_is_written_from_complete_sessions_recorded_alike(tmp_path, monkeypatch):
    from evals.infer_bench import gather
    wrote = {}
    monkeypatch.setattr(gather, "write_set", lambda out, found, **about: wrote.update(repos=[s["repo"] for s, _ in found], **about)
                        or {"turns": 0, "output_tokens": 0, "kind": about["kind"], "copied": 0, "thinking": 0, "copied_reply": 0, "copied_earlier": 0, "sessions": []})
    known = [{"repo": f"o/{n}"} for n in "abcd"]

    def ended(name, end, model="m"):
        d = tmp_path / "rec" / name
        d.mkdir(parents=True, exist_ok=True)
        (d / "session.json").write_text(json.dumps({"end": end, "about": {"model": model}}))
    for name, end in (("d", gather.COMPLETE), ("c", gather.COMPLETE), ("a", "one message took over 5400 s"), ("b", gather.COMPLETE)):
        ended(name, end)
    assert gather.finish(tmp_path, known, 2, 262_144) == 0 and wrote == {"repos": ["o/b", "o/c"], "kind": "mixed", "model": "m"}
    monkeypatch.setattr(gather, "last_usage", lambda rec: [{"prompt_tokens": 216_000, "completion_tokens": 9000 if rec.name == "a" else 10}])
    ended("a", "the agent failed: Prompt is too long")
    assert gather.finish(tmp_path, known, 2, 262_144) == 0 and wrote["repos"] == ["o/a", "o/b"]
    ended("b", gather.COMPLETE, "another")
    with pytest.raises(SystemExit, match="not all recorded the same way"):
        gather.finish(tmp_path, known, 2, 262_144)
    assert [known[slice(*gather.shard(f"{i}/2"))] for i in (0, 1)] == [known[::2], known[1::2]]


def test_the_user_is_asked_again_when_its_thinking_took_the_room(tmp_path, monkeypatch):
    import io
    import random

    from evals.infer_bench import gather
    replies, bodies = [("", "length"), ("Add a flag", "length"), ("Add a flag for it.", "stop")], []

    def urlopen(req, timeout):
        bodies.append(json.loads(req.data))
        text, why = replies[len(bodies) - 1]
        return io.BytesIO(json.dumps({"choices": [{"message": {"content": text}, "finish_reason": why}]}).encode())
    monkeypatch.setattr(gather.urllib.request, "urlopen", urlopen)
    project = gather.Project({"repo": "o/a", "issue": "it breaks"}, tmp_path, Path("/x/bin/python"), Path("/claude"), None)
    assert gather.next_message("http://x", "m", project, [], random.Random(0), "low", 8000)[1] == "Add a flag for it."
    assert len({b["seed"] for b in bodies}) == 3 and bodies[0]["reasoning_effort"] == "low" and "chat_template_kwargs" not in bodies[0]
    assert bodies[0]["max_tokens"] == 9000


def test_gathering_stops_early_on_a_silent_user_and_names_what_cannot_be_prepared(tmp_path, monkeypatch):
    from evals.infer_bench import gather, sandbox
    (tmp_path / "projects.json").write_text(json.dumps({"projects": [{"repo": f"o/{n}"} for n in "abc"]}))
    monkeypatch.setattr(gather, "PROJECTS", tmp_path / "projects.json")
    monkeypatch.setattr(sandbox, "choose", lambda kind, python: None)

    def prepare(self):
        if self.name != "b":
            raise RuntimeError(f"{self.spec['repo']}: no compiler")
    monkeypatch.setattr(gather.Project, "prepare", prepare)
    with pytest.raises(SystemExit) as e:
        run.main(["gather", "--prepare", "--sessions", "3", "--out", str(tmp_path / "set"), "--work", str(tmp_path / "work"),
                  "--python", sys.executable, "--claude", sys.executable])
    monkeypatch.setattr(gather, "model_of", lambda url: "thinker")
    monkeypatch.setattr(gather, "next_message", lambda *a: ("open", ""))
    with pytest.raises(SystemExit, match="thinker wrote no opening message"):
        run.main(["gather", "--url", "http://x", "--sessions", "3", "--out", str(tmp_path / "set"), "--work", str(tmp_path / "work"),
                  "--python", sys.executable, "--claude", sys.executable])
    assert "2 of 3" in str(e.value) and "o/a: no compiler" in str(e.value) and "o/c: no compiler" in str(e.value)


@pytest.mark.parametrize("size,said,end", [
    (238_000, "Prompt is too long", "reached the length"),
    (230_000, "API Error: 400 This model's maximum context length is 262144 tokens", "reached the length"),
    (230_000, "API Error: 500 the engine died", "the agent failed: API Error: 500 the engine died"),
    (40_000, "Prompt is too long", "the agent failed: Prompt is too long")])
def test_a_session_that_filled_its_window_is_complete(server, tmp_path, monkeypatch, size, said, end):
    from types import SimpleNamespace

    from evals.infer_bench import gather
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
                           tokens=240_000, hours=1)
    assert gather.record(project, args, {"kind": "mixed", "model": "m", "user_model": "m"})["end"] == end
    assert room == [32000, min(32000, (262_144 - size + 10_000) // 2)]


def test_fixed_turns_are_the_same_at_every_load_and_never_cached(server, tmp_path):
    from evals.infer_bench import agents, sessions
    out = tmp_path / "set"
    out.mkdir()
    tasks = []
    for j in range(6):
        messages, rows = [{"role": "system", "content": "You code."}, {"role": "user", "content": f"task {j}"}], []
        for i in range(12):
            rows.append({"turn_id": f"{j}:{i}", "upto": len(messages), "recorded_prompt_tokens": 100 * (i + 1), "target_output_tokens": 20})
            messages += [{"role": "assistant", "content": f"said {i}", "reasoning_content": f"thought {i}"}, {"role": "user", "content": f"result {i}"}]
        tasks.append({"task_id": f"s{j}", "tools": [], "messages": messages, "rows": rows})
    text = "".join(json.dumps(t) + "\n" for t in tasks)
    (out / "sessions.jsonl").write_text(text)
    (out / "manifest.json").write_text(json.dumps({"sha256": hashlib.sha256(text.encode()).hexdigest()}))
    assert sessions.set_digest(f"traces:{out}")

    picks = agents.quarters(tasks[0], 0)
    assert [(100 * (i + 1) - 1) // 300 for i in picks] == [0, 1, 2, 3] and picks == agents.quarters(tasks[0], 0)
    for n, k in ((1, 2), (1, 4), (4, 4), (6, 4)):
        plan = agents.rounds(6, n, k, 0)
        scored = [(j, q) for r in plan for j, q, s in r if s]
        assert len(scored) == len(set(scored)) == 6 * k and all(len({j for j, _, _ in r}) == n for r in plan)
    # the turn before stays as it was, so its text is cached; what follows it is not
    own = agents.marked(tasks[0], 5, "ab")
    assert own["messages"][:10] == tasks[0]["messages"][:10] and own["messages"][10]["reasoning_content"] == "[ab] thought 4"
    assert tasks[0]["messages"][10]["content"] == "said 4" and own["messages"][10]["content"] == "[ab] said 4"

    turns = {}
    assert run.main(["run", "--url", server, "--corpus", f"traces:{out}", "--dispatch", "agents:1/2q,agents:1/4q,agents:4/4q", "--engine", "hibana",
                     "--out", str(tmp_path / "run")]) == 0
    for p in (tmp_path / "run" / "cells").glob("*/cell.json"):
        cell = json.loads(p.read_text())
        recs = [json.loads(line) for line in (p.parent / "requests.jsonl").read_text().splitlines()]
        turns[cell["dispatch"]] = {r["item"] for r in recs if r["scored"]}
        assert cell["requests"] == len(turns[cell["dispatch"]]) and not any("scored turns ran" in w for w in cell["invalid"] or [])
    assert turns["agents:1/4q"] == turns["agents:4/4q"] > turns["agents:1/2q"] and len(turns["agents:1/2q"]) == 12
    with pytest.raises(SystemExit, match="7 agents need as many sessions"):
        run.main(["run", "--url", server, "--corpus", f"traces:{out}", "--dispatch", "agents:7/4q", "--engine", "hibana", "--out", str(tmp_path / "no")])
    sp = spec.build(None, corpus="code", sampling="model-card:min_p=0.005,temperature=1.0,top_p=1.0")
    b = agents.body(sp, "m", tasks[0], tasks[0]["rows"][5], "ns ", "on")
    assert (b["min_p"], b["top_p"]) == (0.005, 1.0) and "top_k" not in b


def test_a_stream_with_token_ids_gives_the_draft_rounds(monkeypatch):
    import io
    from array import array

    from evals.infer_bench import client, copying
    chunk = lambda delta, ids=None, **top: "data: " + json.dumps({"choices": [{"delta": delta, "token_ids": ids}], **top}) + "\n\n"  # noqa: E731
    sent = (chunk({"role": "assistant", "content": ""}, prompt_token_ids=[5, 6]) + chunk({"reasoning": "hm"}, [1]) + chunk({"reasoning": "so"}, [2, 3])
            + chunk({}, [4]) + chunk({"content": "yes"}, [7, 8, 9]) + "data: [DONE]\n")
    monkeypatch.setattr(client.urllib.request, "urlopen", lambda req, timeout: io.BytesIO(sent.encode()))
    got = client.stream("http://x", {}, 0.0)
    assert (got["rounds"], got["thought_tokens"], got["error"]) == ([1, 2, 1, 3], 3, None)
    assert got["prompt_ids"].tolist() == [5, 6] and got["output_ids"].tolist() == [1, 2, 3, 4, 7, 8, 9]
    rec = lambda: {"prompt_ids": array("I", [1, 2, 3, 4, 5]), "output_ids": array("I", [9, 1, 2, 3, 4, 5, 8]), "rounds": [1, 3, 3],  # noqa: E731
                   "thought_tokens": 1, "usage": {"completion_tokens": 7}, "error": None}
    recs = [rec(), {**rec(), "scored": False}, {**rec(), "usage": {"completion_tokens": 9}}]
    [r] = copying.streamed(recs)
    assert r["rounds"] == [3, 3] and r["thought"] == 1 and all("prompt_ids" not in x and json.dumps(x) for x in recs)
    s = copying.split([r], None)
    assert s["thinking"] == {} and s["rest"]["copied"]["tokens"] == 2 and s["rest"]["new"]["accept_length"] == 3.0
    assert copying.merged(recs, {"accepted": 12}) is None and copying.merged(recs, None) is None
    assert "server counted 1" in copying.merged(recs, {"accepted": 1})


def test_the_kind_sets_what_the_user_asks_for(tmp_path, monkeypatch):
    import io
    import random

    from evals.infer_bench import gather
    bodies = []

    def urlopen(req, timeout):
        bodies.append(json.loads(req.data)["messages"])
        return io.BytesIO(json.dumps({"choices": [{"message": {"content": "Do it."}, "finish_reason": "stop"}]}).encode())
    monkeypatch.setattr(gather.urllib.request, "urlopen", urlopen)
    project = gather.Project({"repo": "o/a", "issue": "it breaks"}, tmp_path, Path("/x/bin/python"), Path("/claude"), None)
    for kind, (work, opening, moves) in gather.KINDS.items():
        assert gather.next_message("http://x", "m", project, [], random.Random(0), kind=kind)[0] == "open"
        assert opening in bodies[-1][-1]["content"] and work in bodies[-1][0]["content"] and "it breaks" in bodies[-1][0]["content"]
        assert gather.next_message("http://x", "m", project, [("a", "b")], random.Random(0), kind=kind)[0] in moves
    areas = []
    for n in (1, 2, 3):
        gather.next_message("http://x", "m", project, [("a", "b")] * n, random.Random(0), kind="new")
        areas.append(bodies[-1][-1]["content"].split("Subject area: ")[1])
    assert len(set(areas)) == 3 and "prompts" in gather.prompts("new") and not gather.prompts("mixed")


def test_perf_keeps_the_kinds_of_session_apart():
    from evals.infer_bench import perf
    cell = lambda kind, tps, speed: {"dispatch": "agents:4/4q", "corpus": f"traces:/{kind}", "context": "replay", "agents": 4, "kind": kind, "copied": 0.2,  # noqa: E731
                                     "steady_tps": tps, "agent_tps_p10": speed, "ttft_p50_s": 1, "turn_p90_s": 1, "cached_share": 1, "reply_ratio": 1,
                                     "prompt_p50": 1, "requests": 16, "invalid": None}
    pts = perf.points("r", {k: cell(k, *v) for k, v in {"copied": (200, 50), "new": (100, 25)}.items()})
    perf.mark(pts)
    assert [(p["kind"], p["frontier"]) for p in pts] == [("new", True), ("copied", True)]  # a slower kind is not a beaten setting


def test_the_plan_gives_each_length_every_kind_and_each_session_its_own_work():
    from collections import Counter

    from evals.infer_bench import gather, lengths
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
    from evals.infer_bench import lengths
    text = "import os\n\n" + "".join(f"@wraps\ndef part_{i}(x):\n    return x * {i}\n\n" for i in range(20))
    first, *rest = lengths.pieces(text, 100, 23)
    assert first.startswith("@wraps\ndef part_5(x)") and all(p.startswith(("@wraps\ndef", "import os")) for p in rest)
    assert sorted("\n".join([first, *rest]).split()) == sorted(text.split())
    assert len(lengths.pieces("def f():\n" + "    x = 1\n" * 500, 200, 1)[0]) <= 300


def test_a_planned_chat_ends_at_its_length_and_is_tried_again(tmp_path, monkeypatch):
    import io

    from evals.infer_bench import gather, lengths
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
    import gzip

    from evals.infer_bench import copying, gather, lengths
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


def test_pauses_are_the_tools_own_or_a_persons_and_the_same_in_every_run():
    import statistics

    from evals.infer_bench import agents
    assert agents.parse("agents:16/8p") == (16, 8) and agents.paused("agents:16/8p") and not agents.paused("agents:16/8")
    assert agents.pause({"turn_id": "a", "then": "tool", "tool_seconds": 2.5}, 0) == 2.5
    assert agents.pause({"turn_id": "a", "then": "tool", "tool_seconds": 1000}, 0) == agents.PAUSE_CAP
    person = [agents.pause({"turn_id": str(i), "then": "user"}, 0) for i in range(2000)]
    assert statistics.median(person) == pytest.approx(84, rel=0.12) and max(person) == agents.PAUSE_CAP
    assert person[:5] == [agents.pause({"turn_id": str(i), "then": "user"}, 0) for i in range(5)]


def test_a_kind_and_lengths_of_a_set_are_replayed_with_pauses(server, tmp_path, monkeypatch):
    from evals.infer_bench import agents, gather, perf
    out = tmp_path / "set"
    out.mkdir()
    made = [{"task_id": f"{kind}-{k}", "repo": "o/a", "license": "MIT", "kind": kind, "setting": "chat", "target_tokens": k * 1024, "tools": [],
             "messages": [{"role": "user" if i % 2 == 0 else "assistant", "content": f"{kind} {k} {i}"} for i in range(11)],
             "rows": [{"turn_id": f"{kind}-{k}:{i}", "upto": 2 * i + 1, "recorded_prompt_tokens": 100 * (i + 1), "target_output_tokens": 20, "copied": 0.1,
                       "thinking": 0, "copied_reply": 0.1, "copied_earlier": 0.1, "then": "user"} for i in range(6)]} for kind in ("new", "copied") for k in (4, 32)]
    (out / "sessions.jsonl").write_text("".join(json.dumps(s) + "\n" for s in made))
    (out / "manifest.json").write_text(json.dumps({"sha256": gather.digest(out / "sessions.jsonl"), "copied": 0.5, "sessions": [{"kind": "new"}]}))
    assert [t["task_id"] for t in gather.picked(f"traces:{out}@copied@16k-64k")] == ["copied-32"] and len(gather.picked(f"traces:{out}@1k-8k")) == 2
    with pytest.raises(SystemExit, match="neither a kind"):
        gather.picked(f"traces:{out}@old")
    monkeypatch.setattr(agents, "PERSON", (0.05, 0.1))
    for name in ("a", "b"):
        assert run.main(["run", "--url", server, "--corpus", f"traces:{out},traces:{out}@new@1k-8k", "--dispatch", "agents:4/3p", "--engine", "hibana",
                         "--out", str(tmp_path / name)]) == 0
    cells = {c["lengths"]: c for p in (tmp_path / "a" / "cells").glob("*/cell.json") for c in [json.loads(p.read_text())]}
    assert (cells["1k-8k"]["kind"], cells["1k-8k"]["copied"], cells[None]["kind"], cells[None]["copied"]) == ("new", 0.1, "all", 0.5)
    r = perf.perf([tmp_path / "a"], tmp_path / "b")
    assert {x["part"] for x in r["mixes"]} == {"new", "copied", "1k-8k", "16k-32k"} and "no two parts are clearly" in perf.render(r)
    t = {"wait": 0.1, "tokens": 20, "target": 20, "length": 4096}
    sides = [({**t, "decode": 1.0, "kind": k, "task": f"{k}{i % 9}"}, {**t, "decode": d, "kind": k}) for k, d in (("new", 2.0), ("copied", 0.5)) for i in range(18)]
    assert [x["part"] for x in perf.mixes(sides) if x["ci95"][0] > 1] == ["copied"] and [x["part"] for x in perf.mixes(sides) if x["ci95"][1] < 1][0] == "new"
    log = [json.loads(x) for p in (tmp_path / "a" / "cells").glob("*4x3p/requests.jsonl") for x in p.read_text().splitlines()]
    assert all(0.03 < x["pause"] < 0.09 for x in log)
    c = cells[None]
    good = [x for x in log if x["scored"] and x["task"] in {t["task_id"] for t in made}]
    assert good and c["steady_tps"] < 4 * 20 * 12 / c["work_s"]  # the pauses are in the throughput
