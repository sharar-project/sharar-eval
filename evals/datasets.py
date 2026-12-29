"""Pinned datasets: every file an eval reads lives under $HIBANA_RESULTS/datasets (or the former $SHARAR_RESULTS; default:
Hibana's, $XDG_DATA_HOME/hibana or ~/.local/share/hibana, or the former .../sharar while only that exists), is fetched
from a pinned source and checked against evals/datasets.sha256.

    sharar-eval datasets fetch     # download what is missing, then check everything
    sharar-eval datasets check     # check only
"""
from __future__ import annotations

import gzip
import hashlib
import io
import os
import sys
import tarfile
import urllib.request
import zipfile
from pathlib import Path

from evals.env import former, setting


def results_root() -> Path:
    """$HIBANA_RESULTS (or $SHARAR_RESULTS), else Hibana's default results directory."""
    if root := setting("RESULTS"):
        return Path(root).expanduser()
    data = Path(os.environ.get("XDG_DATA_HOME") or Path.home() / ".local" / "share")
    return former(data / "hibana", data / "sharar")


ROOT = results_root() / "datasets"
PINS = Path(__file__).resolve().parent / "datasets.sha256"

GH = "https://raw.githubusercontent.com"
URL_NLP = f"{GH}/google-research/url-nlp/452a21ad3dae5668c06ceeac21ff073e1e40f9be/mgsm"
NLTK = f"{GH}/nltk/nltk_data/550b6625bcef1f2abff2ff770a5a0d272c9c6b2a/packages"
NLTK_PACKAGES = ("tokenizers/punkt", "tokenizers/punkt_tab", "corpora/stopwords", "taggers/averaged_perceptron_tagger_eng")
MMLU = "https://huggingface.co/datasets/cais/mmlu/resolve/c30699e8356da336a370243923dbaf21066bb9fe/all"
HOTPOT = "https://huggingface.co/datasets/hotpotqa/hotpot_qa/resolve/1908d6afbbead072334abe2965f91bd2709910ab/distractor"
LCB = "https://huggingface.co/datasets/livecodebench/code_generation_lite/resolve/0fe84c3912ea0c4d4a78037083943e8f0c4dd505"
AGENTPERF = f"{GH}/ArtificialAnalysis/aa-agentperf-local/1fe80568c1e4b81b338ef276ccc6874a36d3704d/agentperf_local/data/replays/agentperf-default-v1"
AGENTPERF_TASKS = ("task_meeting_council_budget", "task_meeting_council_votes", "task_k8s_debugging",
                   "task_meeting_searchable_index", "task_skill_search", "django__django-15851", "django__django-14500",
                   "sphinx-doc__sphinx-10614")
AGENTPERF_FILES = ["replay/agentperf-default-v1/manifest-arm64.json",
                   *(f"replay/agentperf-default-v1/traces/{t}.jsonl" for t in AGENTPERF_TASKS)]
MRCR = "https://huggingface.co/datasets/openai/mrcr/resolve/f4c69fae7cf81f7ca26b9fee34b392a50f6b8a1d"
MRCR_FILES = [f"mrcr/{n}needle_{k}.parquet" for n in (2, 4, 8) for k in (0, 1)]  # about 1.4 GB in all
LONGPROC = "https://huggingface.co/datasets/PrincetonPLI/LongProc/resolve/44680d434edc994c0ebac7f6eaa214c3a2fbdc88"
LONGPROC_FILES = [f"longproc/{task}_{level}.parquet" for task in ("html_to_tsv", "path_traversal", "tom_tracking")
                  for level in ("0.5k", "2k", "8k")]
SWE_TRACES = "https://huggingface.co/datasets/nvidia/Open-SWE-Traces/resolve/ff9795fd83e47a856aacbbe8c3775ba5ec3100c8/data"
SWE_TRACES_FILE = "open-swe-traces/claudecode-flashnext.parquet"  # CC-BY-4.0, 209 MB, 2,500 Claude Code sessions
FILES = {  # dataset path: pinned source URL
    "accuracy/gsm8k_test.jsonl": f"{GH}/openai/grade-school-math/3101c7d5072418e28b9008a6636bde82a006892c/grade_school_math/data/test.jsonl",
    "accuracy/HumanEval.jsonl.gz": f"{GH}/openai/human-eval/6d43fb980f9fee3c892a914eda09951f772ad10d/data/HumanEval.jsonl.gz",
    "accuracy/mbpp.jsonl": f"{GH}/google-research/google-research/f82046ba5aabbbb427dbfd38a254d26bff08b533/mbpp/mbpp.jsonl",
    **{f"accuracy/mgsm/mgsm_{lang}.tsv": f"{URL_NLP}/mgsm_{lang}.tsv"
       for lang in ("bn", "de", "en", "es", "fr", "ja", "ru", "sw", "te", "th", "zh")},
    SWE_TRACES_FILE: f"{SWE_TRACES}/claudecode/qwen38_flash_next/swe-rebench-v2/train-00002-of-00008.parquet",
    "math500/test.jsonl": "https://huggingface.co/datasets/HuggingFaceH4/MATH-500/resolve/6e4ed1a2a79af7d8630a6b768ec859cb5af4d3be/test.jsonl",
    **{f"nltk/{p}.zip": f"{NLTK}/{p}.zip" for p in NLTK_PACKAGES},
    # IFBench's test set as its checker's commit bundles it (Hugging Face's copy: the same items, float kwargs)
    "hard/ifbench.jsonl": f"{GH}/allenai/IFBench/1c40f0c10d9b5c5c2f10a175a28007ebb64f7f4d/ifbench/data/IFBench_test.jsonl",
    # RULER v2 sources (evals/ruler2.py generates the sets from them)
    "ruler2/src/mmlu_test.parquet": f"{MMLU}/test-00000-of-00001.parquet",
    "ruler2/src/mmlu_auxiliary_train.parquet": f"{MMLU}/auxiliary_train-00000-of-00001.parquet",
    **{f"ruler2/src/hotpot_{n}.parquet": f"{HOTPOT}/{n}.parquet"
       for n in ("train-00000-of-00002", "train-00001-of-00002", "validation-00000-of-00001")},
    # LiveCodeBench release_v6's last file: the 175 problems release_v6 added (evals/lcb.py)
    "lcb/test6.jsonl": f"{LCB}/test6.jsonl",
    "long_context/tokenizer.json": "https://huggingface.co/RadixArk/Qwen3.8-27B-NVFP4/resolve/319f741cce68d7914884900c138a1fbb70a42f30/tokenizer.json",
    # Agent replay (evals/agent_replay.py): Artificial Analysis agentperf-local v0.3.4's default replay, 8 tasks, 168 turns
    **{name: f"{AGENTPERF}/{name.split('/', 2)[2]}" for name in AGENTPERF_FILES},
    # Long-context corpora of infer-bench (evals/infer_bench/longctx.py): OpenAI MRCR and LongProc's rendered prompts
    **{name: f"{MRCR}/{name[5:].split('_')[0]}/{name[5:]}" for name in MRCR_FILES},
    **{name: f"{LONGPROC}/{name[9:-8]}/test-00000-of-00001.parquet" for name in LONGPROC_FILES},
}
# Needle corpus: CPython 3.12.7's Lib/*.py in path order, cut after the file that passes CORPUS_CHARS
# (about 800K tokens, enough for the default lengths 10K-262K on fresh slices).
CPYTHON = "https://codeload.github.com/python/cpython/tar.gz/c30085b0b5da62db9f0eba78e794772ff61b03cc"
CORPUS_CHARS = 3_000_000


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def pins() -> dict[str, str]:
    out = {}
    for line in PINS.read_text().splitlines():
        if line.strip():
            digest, name = line.split(maxsplit=1)
            out[name.strip()] = digest
    return out


def check(names: list[str] | None = None) -> dict[str, str]:
    """sha256 of each named dataset file (all pinned files by default); exits on a missing or changed file."""
    pinned = pins()
    bad = []
    for name in names or sorted(pinned):
        path = ROOT / name
        if name not in pinned:
            bad.append(f"{name}: not pinned in {PINS.name}")
        elif not path.is_file():
            bad.append(f"{name}: missing (sharar-eval datasets fetch)")
        elif sha256(path) != pinned[name]:
            bad.append(f"{name}: sha256 differs from {PINS.name}")
    if bad:
        raise SystemExit("datasets under " + str(ROOT) + ":\n  " + "\n  ".join(bad))
    return {name: pinned[name] for name in names or sorted(pinned)}


def download(url: str) -> bytes:
    headers = {"Authorization": f"Bearer {os.environ['HF_TOKEN']}"} if "huggingface.co" in url and os.environ.get("HF_TOKEN") else {}
    with urllib.request.urlopen(urllib.request.Request(url, headers=headers), timeout=600) as r:
        return r.read()


def build_corpus() -> bytes:
    parts, size = [], 0
    with tarfile.open(fileobj=io.BytesIO(download(CPYTHON)), mode="r:gz") as tar:
        members = sorted((m for m in tar.getmembers() if m.isfile() and m.name.endswith(".py") and "/Lib/" in m.name),
                         key=lambda m: m.name.split("/Lib/", 1)[1])
        for m in members:
            rel = m.name.split("/Lib/", 1)[1]
            text = tar.extractfile(m).read().decode("utf-8", errors="replace")
            parts.append(f"\n# ===== {rel} =====\n{text}")
            size += len(parts[-1])
            if size >= CORPUS_CHARS:
                break
    return "".join(parts).encode()


def fetch_files(names) -> None:
    """Download the named FILES entries that are missing."""
    for name in names:
        path = ROOT / name
        if path.is_file():
            continue
        print(f"fetch {name}", flush=True)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(download(FILES[name]))


def ensure(names: list[str]) -> dict[str, str]:
    """Fetch the named pinned files if missing, then check them (an eval's own files, without a full fetch)."""
    fetch_files(names)
    return check(names)


def fetch() -> None:
    fetch_files(FILES)
    he = ROOT / "accuracy/HumanEval.jsonl"
    if not he.is_file():
        he.write_bytes(gzip.decompress((ROOT / "accuracy/HumanEval.jsonl.gz").read_bytes()))
    for p in NLTK_PACKAGES:
        if not (ROOT / "nltk" / p).is_dir():
            zipfile.ZipFile(ROOT / f"nltk/{p}.zip").extractall((ROOT / "nltk" / p).parent)
    corpus = ROOT / "long_context/corpus.txt"
    if not corpus.is_file():
        print("fetch long_context/corpus.txt (CPython 3.12.7 Lib)", flush=True)
        corpus.parent.mkdir(parents=True, exist_ok=True)
        corpus.write_bytes(build_corpus())
    from evals import ruler2  # generated from the pinned sources with the pinned tokenizer (about 15 minutes)
    for length in ruler2.LENGTHS.values():
        if not (ROOT / f"ruler2/ruler2-{length}.jsonl").is_file():
            print(f"generate ruler2/ruler2-{length}.jsonl", flush=True)
            ruler2.prepare(length)
    if not all((ROOT / "hard" / f).is_file() for f in ("mmlupro.jsonl", "gpqa_diamond.jsonl", "ifeval.jsonl", "wmt24pp.jsonl")):
        from evals import hard_eval  # needs pyarrow; GPQA is gated (HF_TOKEN)
        hard_eval.fetch()
    from evals import tbench  # Terminal-Bench needs harbor (uv tool install); skipped without it
    if tbench.HARBOR.is_file() and not (ROOT / tbench.MANIFEST).is_file():
        print("fetch tbench (harbor download)", flush=True)
        tbench.fetch()
    names = [n for n in pins() if tbench.HARBOR.is_file() or not n.startswith("tbench/")]
    check(names)
    print(f"{len(names)} pinned files match {PINS.name}" + ("" if len(names) == len(pins()) else " (Terminal-Bench skipped: no .venv-harbor)"))


def main() -> int:
    cmd = sys.argv[1] if len(sys.argv) > 1 else ""
    if cmd == "fetch":
        fetch()
    elif cmd == "check":
        print(f"all {len(check())} pinned files match {PINS.name}")
    else:
        print(__doc__)
        return 0 if cmd in ("-h", "--help") else 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
