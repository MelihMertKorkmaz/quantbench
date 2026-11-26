"""Fetch the third-party evaluation code we run but do not redistribute, pinned by commit and SHA256.

  .venv/bin/python scripts/fetch_third_party.py

Qwen's BigCodeBench scorer (QwenLM/Qwen2.5-Coder, now QwenLM/Qwen3-Coder, `qwencoder-eval/instruct/BigCodeBench/`):
the code behind the published Qwen2.5-Coder BigCodeBench numbers. The repository declares no license, so it is not
committed here: this script downloads it into third_party/ (git-ignored) and checks every file.
The data JSON (BigCodeBench v0.1.0_hf, Apache-2.0) is pinned in data/benchmarks/ and copied next to the code,
where Qwen's data loader expects it.

Reference files of Qwen's EvalPlus protocol (same repository and commit, `qwencoder-eval/instruct/eval_plus/`), and
the two EvalPlus files of the version Qwen vendors (evalplus/evalplus@899b2b3, Apache-2.0): read only, by
docs/refs/qwen_eval_protocol.md and one test. They go to third_party/qwen_eval_ref/.

NLTK data (nltk/nltk_data, gh-pages): five packages that BigCodeBench tasks download at run time, which our offline
sandbox cannot do. Checked against NLTK's index (MD5) when pinned on 2026-10-28, then by SHA256; unpacked into
third_party/nltk_data/ the way nltk.download does, and mounted read-only at /usr/share/nltk_data in the sandbox.
"""
from __future__ import annotations

import hashlib
import shutil
import sys
import urllib.request
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
COMMIT = "33bc6aabd7791ad7b32f7e92104f11f2359ba890"
BASE = f"https://raw.githubusercontent.com/QwenLM/Qwen3-Coder/{COMMIT}/qwencoder-eval/instruct/BigCodeBench/"
DEST = ROOT / "third_party" / "qwen_bigcodebench"
FILES = {
    "__init__.py": "da556cf4bc44f5922a7b610aaa9e875111f4bb670a7ce8d2755b45fad532c9e0",
    "evaluate.py": "260e56d72ac1a520c724c8989f03aa59cd57c412a5a4d439bd9ba85cf673c6ed",
    "sanitize.py": "bb9cc964366c987ee0017c841d381699a05a75ec81251da8ebb1faef87e1d00c",
    "syncheck.py": "0dc3c76e71f4f0de1dbc59485b8b645ceb09f8a893194cb3b05aba3dbdb8db1a",
    "custom_inspect.py": "189173674bcb5297e4750a99c7000132ce56e930a2f1a5233d4c8a0f9cd824a6",
    "data/__init__.py": "69dfa09aaa637f1c19ec1394a996846e9f6d07a193cd0c6810628d5570d09918",
    "data/bigcodebench.py": "8e0a7a2d7feabcb9c48c422c5b9090729fa6dab0e3f693bad380d841dbd10882",
    "data/utils.py": "a65a9641acc3e387ffbe1d8037fac09db1737418b3a15932ce7812059a0f6b05",
    "eval/__init__.py": "2e2617e9ee65e9b9b01a3ba8d8f638daf02df7100fa41482bf3ec33bc7287c2f",
    "eval/utils.py": "d2100470337a7ad4bc733c6b1bd3405257dbe3a2ba2d01a35de9ae06920d9a87",
    "eval/_special_oracle.py": "0cf930163987d30f455547aec6cbc500a154bc58a2eb109aa247ef4e0962448b",
    "gen/__init__.py": "7952440f3bd47b4f97f628b3d529dab58e57c42766f9e0594b4d4ccf55882dbb",
    "gen/util/__init__.py": "4ad5daf1f44afd4342582e162bd9f9b22a7a1d644927cb7c2f38a4ea65d2d178",
    # reference only (prompt, decoding, run script); not executed by the harness
    "generate.py": "21738e2651c2a7a91b89d5e66411dc3d975cc8037097007b80c2964cb239ae88",
    "model.py": "45e4f627304ef9ca231c0eede6e4d6feee798ddbbbeedbb522be67a64af6f17a",
    "test.sh": "e8eaa82ec3bd090a928c781a60d4881b6c9bfdab3c66ed05891dc43d6ace898d",
    "requirements.txt": "7ddfb871b5d8a89099fcf670a8113f6ab9a1d5ae952761d58ca300f648d6850b",
}
# pinned data/benchmarks/ file -> name Qwen's loader reads (data/bigcodebench.py: bigcodebench_{subset}.json)
DATA = {"bigcodebench_v0.1.0_hf_full.json": "data/bigcodebench_full.json",
        "bigcodebench_v0.1.0_hf_hard.json": "data/bigcodebench_hard.json"}

REF_DEST = ROOT / "third_party" / "qwen_eval_ref"
EVALPLUS_COMMIT = "899b2b31bbe8d6e12337b865a8aa03fcd57c1121"
# local name -> (URL, SHA256)
REFS = {
    "generate.py": (f"https://raw.githubusercontent.com/QwenLM/Qwen3-Coder/{COMMIT}/qwencoder-eval/instruct/eval_plus/generate.py",
                    "decd6f5cf803ba905439f2766a6f64108bde48f1502a67ae14a6c24576c82b5b"),
    "model.py": (f"https://raw.githubusercontent.com/QwenLM/Qwen3-Coder/{COMMIT}/qwencoder-eval/instruct/eval_plus/model.py",
                 "5daaff624619433ae2319234f4790082317a3e58a727e60d872e1a469ac75eec"),
    "requirements.txt": (f"https://raw.githubusercontent.com/QwenLM/Qwen3-Coder/{COMMIT}/qwencoder-eval/instruct/eval_plus/requirements.txt",
                         "b791653d6493e1deafa81d1226cefcf7f209311261852eb318f15c272d0e836d"),
    "test.sh": (f"https://raw.githubusercontent.com/QwenLM/Qwen3-Coder/{COMMIT}/qwencoder-eval/instruct/eval_plus/test.sh",
                "f6630cfc0e49bc9b36efe68626f58a7d8515cbc3c781a574b148ffce739c0558"),
    "evalplus_899b2b3_sanitize.py": (f"https://raw.githubusercontent.com/evalplus/evalplus/{EVALPLUS_COMMIT}/evalplus/sanitize.py",
                                     "0a93a25f22bf3f46ecedd62a9bdd5414cc54ca069dab188267201924fbb0a0a7"),
    "evalplus_899b2b3_setup.cfg": (f"https://raw.githubusercontent.com/evalplus/evalplus/{EVALPLUS_COMMIT}/setup.cfg",
                                   "3864b65f692d00546a4b73c4f9e20014afd640795ecbe0aef5e9e3edf6be603a"),
}

NLTK_BASE = "https://raw.githubusercontent.com/nltk/nltk_data/gh-pages/packages/"
NLTK_DEST = ROOT / "third_party" / "nltk_data"
# path under packages/ -> (size in bytes, SHA256); NLTK index MD5s matched on download
NLTK = {
    "corpora/stopwords.zip": (37733, "48c0e52d8b52546e827f53761fb30300c0ab94f70660d28bd65ba0a86270946b"),
    "tokenizers/punkt.zip": (13905355, "51c3078994aeaf650bfc8e028be4fb42b4a0d177d41c012b6a983979653660ec"),
    "corpora/words.zip": (757777, "54ed02917d6771dcc3e8141218960d020947f7f2ccfd9ac9b320979349746015"),
    "sentiment/vader_lexicon.zip": (90486, "8adba4294eef3964d820bf655e37e61bdc3a341994356af59b74fb3b4a36ce5c"),
    "taggers/averaged_perceptron_tagger.zip": (2526731, "e1f13cf2532daadfd6f3bc481a49859f0b8ea6432ccdcd83e6a49a5f19008de9"),
}


def sha256(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def fetch() -> None:
    for rel, digest in FILES.items():
        out = DEST / rel
        if out.exists() and sha256(out.read_bytes()) == digest:
            continue
        with urllib.request.urlopen(BASE + rel, timeout=60) as r:
            data = r.read()
        if sha256(data) != digest:
            raise SystemExit(f"SHA256 mismatch for {rel}: upstream changed; do not use it unchecked")
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_bytes(data)
    sums = dict(reversed(l.split()) for l in (ROOT / "data/benchmarks/SHA256SUMS").read_text().splitlines())
    for src, rel in DATA.items():
        path = ROOT / "data" / "benchmarks" / src
        if sha256(path.read_bytes()) != sums[src]:
            raise SystemExit(f"{path} does not match data/benchmarks/SHA256SUMS")
        shutil.copyfile(path, DEST / rel)
    (DEST / "COMMIT").write_text(f"QwenLM/Qwen3-Coder {COMMIT} qwencoder-eval/instruct/BigCodeBench\n")
    print(f"ok: {len(FILES)} files + {len(DATA)} data files in {DEST.relative_to(ROOT)}")


def fetch_refs() -> None:
    for name, (url, digest) in REFS.items():
        out = REF_DEST / name
        if out.exists() and sha256(out.read_bytes()) == digest:
            continue
        with urllib.request.urlopen(url, timeout=60) as r:
            data = r.read()
        if sha256(data) != digest:
            raise SystemExit(f"SHA256 mismatch for {name}: upstream changed; do not use it unchecked")
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_bytes(data)
    print(f"ok: {len(REFS)} reference files in {REF_DEST.relative_to(ROOT)}")


def safe_extract(zf: zipfile.ZipFile, dest: Path) -> None:
    """Unzip, refusing members that would land outside dest."""
    root = dest.resolve()
    for m in zf.infolist():
        target = (dest / m.filename).resolve()
        if root not in target.parents and target != root:
            raise SystemExit(f"unsafe path in zip: {m.filename}")
    zf.extractall(dest)


def fetch_nltk() -> None:
    for rel, (size, digest) in NLTK.items():
        zpath = NLTK_DEST / rel
        if not (zpath.exists() and sha256(zpath.read_bytes()) == digest):
            with urllib.request.urlopen(NLTK_BASE + rel, timeout=120) as r:
                data = r.read()
            if len(data) != size or sha256(data) != digest:
                raise SystemExit(f"NLTK package {rel} does not match its pin")
            zpath.parent.mkdir(parents=True, exist_ok=True)
            zpath.write_bytes(data)
        with zipfile.ZipFile(zpath) as zf:
            safe_extract(zf, zpath.parent)
    print(f"ok: {len(NLTK)} NLTK packages in {NLTK_DEST.relative_to(ROOT)}")


if __name__ == "__main__":
    fetch()
    fetch_refs()
    fetch_nltk()
    sys.exit(0)
