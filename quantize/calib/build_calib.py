"""Build the calibration corpora and the held-out eval texts.

Outputs (see docs/learn/quantization_calibration.md, section 6):
  data/calib/code_v1/  70% Python instruct pairs, 20% raw Python, 10% WikiText-2 train
  data/calib/wiki_v1/  100% WikiText-2 train (ablation)
    calib.txt          one token stream, imatrix reads all of it
    calib.parquet      same stream, one row per doc, column "text" (EXL2 reads rows in order)
    calib_awq.jsonl    same stream cut into 512-token blocks (AWQ takes the first 256)
    manifest.json      sources, revisions, filters, decontamination counts, realized mix, SHA256
  data/eval_text/code_heldout.txt  code docs never used for calibration (PPL/KLD)
  data/eval_text/wiki_test.txt     WikiText-2 test (PPL/KLD)

Plain text only, no chat template tokens: EXL2 tokenizes calibration rows
without parsing special tokens, so this keeps the three tools on one stream.

Run from the repo root (raw data must be downloaded first, see docs/learn):
  .venv/bin/python -m quantize.calib.build_calib
"""
from __future__ import annotations

import argparse
import json
import random
import re
from pathlib import Path

import numpy as np
import pandas as pd
from tokenizers import Tokenizer

from quantize.common import CALIB_DIR, HF_DIRS, ROOT, now_iso, sha256_file

RAW = ROOT / "data" / "raw"
EVAL_DIR = ROOT / "data" / "eval_text"
TOKENIZER = HF_DIRS["14b"] / "tokenizer.json"   # Qwen2.5-Coder 3B/7B/14B share one vocab

SOURCES = {
    "instruct": dict(repo="bigcode/self-oss-instruct-sc2-exec-filter-50k",
                     revision="356bb069eee815daa6e23e9a282eeefe1490ad44", license="odc-by",
                     file="self-oss-instruct/data/train-00000-of-00001.parquet"),
    "pycode": dict(repo="codeparrot/codeparrot-clean-valid",
                   revision="4db92d2ec0c1b4c41eeb439cfae16854511d9dcd", license="per file, permissive only",
                   file="codeparrot-clean-valid/file-000000000054.json.gz"),
    "wiki": dict(repo="Salesforce/wikitext", revision="b08601e04326c79dfdd32d625aee71d232d685c3",
                 license="cc-by-sa-3.0", file="wikitext/wikitext-2-raw-v1/train-00000-of-00001.parquet"),
}
WIKI_TEST = "wikitext/wikitext-2-raw-v1/test-00000-of-00001.parquet"

PERMISSIVE = {"mit", "apache-2.0", "bsd-3-clause", "bsd-2-clause", "isc", "unlicense", "cc0-1.0"}
PYCODE_FILTER = dict(min_bytes=1024, max_bytes=12000, max_line=1000, min_alpha_frac=0.25)

NGRAM = 10
TARGET_TOKENS = 262_144              # 512 imatrix chunks of 512
HELDOUT_TOKENS = 51_200              # 100 PPL chunks of 512
AWQ_BLOCK = 512
OVERSHOOT = 1.02                     # take 2% extra per source so the final cut keeps the ratios
SEP = "\n\n"

CORPORA = {
    "code_v1": {"instruct": 0.7, "pycode": 0.2, "wiki": 0.1},
    "wiki_v1": {"wiki": 1.0},
}
HELDOUT_MIX = {"instruct": 7 / 9, "pycode": 2 / 9}
# What each tool reads from the front of the stream (verified in tool code).
TOOL_PREFIXES = {
    "awq": 256 * AWQ_BLOCK,          # num_calibration_samples=256, max_seq_length=512, no shuffle
    "exl2_measure": 16 * 2048,       # -mr 16 -ml 2048
    "exl2": 100 * 2048,              # -r 100 -l 2048
    "imatrix": TARGET_TOKENS,        # -c 512, all chunks
}


# ---------- text helpers (unit tested) ----------

def format_instruct(instruction: str, response: str) -> str:
    return f"### Instruction\n{instruction.strip()}\n\n### Response\n{response.strip()}"


def normalize_newlines(text: str) -> str:
    """Some raw files use CRLF; tools and Python readers would see different bytes."""
    return text.replace("\r\n", "\n").replace("\r", "\n")


def word_ngrams(text: str, n: int = NGRAM) -> set[tuple[str, ...]]:
    words = text.split()
    return {tuple(words[i:i + n]) for i in range(len(words) - n + 1)}


def is_contaminated(text: str, bench: set[tuple[str, ...]], n: int = NGRAM) -> bool:
    words = text.split()
    return any(tuple(words[i:i + n]) in bench for i in range(len(words) - n + 1))


def wiki_articles(rows: list[str]) -> list[str]:
    """Group WikiText rows into articles; a top-level heading looks like ' = Title = '."""
    articles, cur = [], []
    for row in rows:
        if re.match(r"^ = [^=].* = \n$", row) and cur:
            articles.append("".join(cur).strip())
            cur = []
        cur.append(row if row else "\n")
    if cur:
        articles.append("".join(cur).strip())
    return [a for a in articles if a]


def cut_to_tokens(text: str, n_tokens: int, tok: Tokenizer) -> str:
    """Longest prefix of text that holds the first n_tokens tokens."""
    enc = tok.encode(text, add_special_tokens=False)
    if len(enc.ids) <= n_tokens:
        return text
    return text[:enc.offsets[n_tokens - 1][1]]


def split_blocks(text: str, block: int, tok: Tokenizer) -> list[str]:
    """Cut text at every block-th token boundary. The blocks join back to text exactly."""
    offsets = tok.encode(text, add_special_tokens=False).offsets
    starts = [0] + [offsets[i][0] for i in range(block, len(offsets), block)]
    return [text[a:b] for a, b in zip(starts, starts[1:] + [len(text)])]


def stream_from_docs(docs: list[str], n_tokens: int, tok: Tokenizer) -> tuple[str, list[str]]:
    """Join docs with SEP, cut at n_tokens. Returns the stream and its rows (one per doc, last one clipped)."""
    pieces = [d + SEP for d in docs]
    stream = cut_to_tokens("".join(pieces), n_tokens, tok)
    rows, pos = [], 0
    for p in pieces:
        if pos >= len(stream):
            break
        rows.append(p[:len(stream) - pos])
        pos += len(p)
    assert "".join(rows) == stream
    return stream, rows


# ---------- data loading ----------

def benchmark_ngrams(n: int = NGRAM) -> tuple[set, dict]:
    from evalplus.data import get_human_eval_plus, get_mbpp_plus
    import evalplus.data.humaneval as he_mod
    import evalplus.data.mbpp as mbpp_mod

    bench = set()
    he, mbpp = get_human_eval_plus(), get_mbpp_plus()
    for p in he.values():
        for field in ("prompt", "canonical_solution", "test"):
            bench |= word_ngrams(p[field], n)
    for p in mbpp.values():
        for field in ("prompt", "canonical_solution", "assertion"):
            bench |= word_ngrams(p[field], n)
    info = {"humaneval_plus": {"version": he_mod.HUMANEVAL_PLUS_VERSION, "problems": len(he)},
            "mbpp_plus": {"version": mbpp_mod.MBPP_PLUS_VERSION, "problems": len(mbpp)},
            "fields": "HumanEval+: prompt, canonical_solution, test; MBPP+: prompt, canonical_solution, assertion",
            "ngram_words": n, "n_bench_ngrams": len(bench)}
    return bench, info


def load_pools() -> dict[str, list[str]]:
    s = pd.read_parquet(RAW / SOURCES["instruct"]["file"], columns=["instruction", "response"])
    instruct = [format_instruct(i, r) for i, r in zip(s.instruction, s.response)]

    c = pd.read_json(RAW / SOURCES["pycode"]["file"], lines=True, compression="gzip")
    f = PYCODE_FILTER
    keep = (c.license.isin(PERMISSIVE) & ~c.autogenerated & c["size"].between(f["min_bytes"], f["max_bytes"])
            & (c.line_max <= f["max_line"]) & (c.alpha_frac >= f["min_alpha_frac"]))
    pycode = c.loc[keep].drop_duplicates("hash").content.str.strip().tolist()

    w = pd.read_parquet(RAW / SOURCES["wiki"]["file"])
    wiki = wiki_articles(w.text.tolist())
    pools = {"instruct": instruct, "pycode": pycode, "wiki": wiki}
    return {k: [normalize_newlines(d) for d in v] for k, v in pools.items()}


def take_docs(pool: list[str], quota: int, tok: Tokenizer, bench: set, stats: dict) -> list[str]:
    """Pop clean docs from the front of a shuffled pool until quota tokens are reached."""
    out, n = [], 0
    while n < quota:
        doc = pool.pop()
        stats["examined"] += 1
        if is_contaminated(doc, bench):
            stats["dropped"] += 1
            continue
        out.append(doc)
        n += len(tok.encode(doc, add_special_tokens=False).ids)
    stats["taken"] += len(out)
    stats["tokens"] += n
    return out


def realized_mix(rows: list[str], labels: list[str], tok: Tokenizer, prefixes: dict) -> dict:
    """Token share of each source inside each tool's prefix of the stream."""
    stream = "".join(rows)
    starts = np.cumsum([0] + [len(r) for r in rows[:-1]])
    tok_starts = np.array([o[0] for o in tok.encode(stream, add_special_tokens=False).offsets])
    tok_label = np.array(labels)[np.searchsorted(starts, tok_starts, side="right") - 1]
    out = {}
    for tool, n in prefixes.items():
        lab = tok_label[:n]
        out[tool] = {s: round(float((lab == s).mean()), 4) for s in sorted(set(labels))}
    return out


# ---------- writers ----------

def write_corpus(name: str, stream: str, rows: list[str], meta: dict, tok: Tokenizer) -> None:
    out = CALIB_DIR / name
    out.mkdir(parents=True, exist_ok=True)
    (out / "calib.txt").write_text(stream)
    pd.DataFrame({"text": rows}).to_parquet(out / "calib.parquet", index=False)
    blocks = split_blocks(stream, AWQ_BLOCK, tok)
    with open(out / "calib_awq.jsonl", "w") as f:
        for b in blocks:
            f.write(json.dumps({"text": b}) + "\n")
    meta["n_tokens"] = len(tok.encode(stream, add_special_tokens=False).ids)
    meta["n_rows"] = len(rows)
    meta["n_awq_blocks"] = len(blocks)
    meta["files"] = {p: sha256_file(out / p) for p in ("calib.txt", "calib.parquet", "calib_awq.jsonl")}
    (out / "manifest.json").write_text(json.dumps(meta, indent=2) + "\n")
    print(f"{name}: {meta['n_tokens']} tokens, {len(rows)} rows, {len(blocks)} AWQ blocks -> {out}")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--target-tokens", type=int, default=TARGET_TOKENS)
    ap.add_argument("--heldout-tokens", type=int, default=HELDOUT_TOKENS)
    args = ap.parse_args()

    tok = Tokenizer.from_file(str(TOKENIZER))
    bench, bench_info = benchmark_ngrams()
    pools = load_pools()
    rng = random.Random(args.seed)
    for docs in pools.values():
        rng.shuffle(docs)    # take_docs pops from the end, so order is fixed by the seed
    pool_sizes = {k: len(v) for k, v in pools.items()}
    stats = {k: {"examined": 0, "dropped": 0, "taken": 0, "tokens": 0} for k in pools}

    # Held-out code first, so its docs can never appear in a calibration corpus.
    held = {s: take_docs(pools[s], int(r * args.heldout_tokens * OVERSHOOT), tok, bench, stats[s])
            for s, r in HELDOUT_MIX.items()}
    held_docs = [d for docs in held.values() for d in docs]
    rng.shuffle(held_docs)
    heldout, _ = stream_from_docs(held_docs, args.heldout_tokens, tok)
    heldout_stats = {k: dict(v) for k, v in stats.items()}

    EVAL_DIR.mkdir(parents=True, exist_ok=True)
    (EVAL_DIR / "code_heldout.txt").write_text(heldout)
    wt = pd.read_parquet(RAW / WIKI_TEST).text.tolist()
    (EVAL_DIR / "wiki_test.txt").write_text("".join(r if r else "\n" for r in wt))

    for name, mix in CORPORA.items():
        stats = {k: {"examined": 0, "dropped": 0, "taken": 0, "tokens": 0} for k in mix}
        picked = []
        for s, r in mix.items():
            docs = take_docs(pools[s], int(r * args.target_tokens * OVERSHOOT), tok, bench, stats[s])
            picked += [(s, d) for d in docs]
        rng.shuffle(picked)
        stream, rows = stream_from_docs([d for _, d in picked], args.target_tokens, tok)
        labels = [s for s, _ in picked][:len(rows)]
        meta = {
            "name": name, "created": now_iso(), "seed": args.seed, "format": "plain text, no special tokens",
            "instruct_template": format_instruct("{instruction}", "{response}"), "doc_separator": SEP,
            "target_tokens": args.target_tokens, "mix_target": mix,
            "mix_realized": realized_mix(rows, labels, tok, TOOL_PREFIXES), "tool_prefix_tokens": TOOL_PREFIXES,
            "tokenizer": {"path": str(TOKENIZER.relative_to(ROOT)), "sha256": sha256_file(TOKENIZER)},
            "sources": {s: SOURCES[s] for s in mix},
            "pycode_filter": {**PYCODE_FILTER, "licenses": sorted(PERMISSIVE)} if "pycode" in mix else None,
            "pool_sizes": {s: pool_sizes[s] for s in mix},
            "decontamination": {**bench_info, "per_source": stats},
        }
        write_corpus(name, stream, rows, meta, tok)

    held_meta = {
        "created": now_iso(), "seed": args.seed, "mix_target": HELDOUT_MIX,
        "code_heldout": {"n_tokens": len(tok.encode(heldout, add_special_tokens=False).ids),
                         "sha256": sha256_file(EVAL_DIR / "code_heldout.txt"), "decontamination": heldout_stats},
        "wiki_test": {"source": {**SOURCES["wiki"], "file": WIKI_TEST}, "note": "HF parquet rows joined, blank rows as newlines",
                      "n_tokens": len(tok.encode((EVAL_DIR / "wiki_test.txt").read_text(), add_special_tokens=False).ids),
                      "sha256": sha256_file(EVAL_DIR / "wiki_test.txt")},
    }
    (EVAL_DIR / "manifest.json").write_text(json.dumps(held_meta, indent=2) + "\n")
    print(f"held-out code: {held_meta['code_heldout']['n_tokens']} tokens; "
          f"wiki test: {held_meta['wiki_test']['n_tokens']} tokens -> {EVAL_DIR}")


if __name__ == "__main__":
    main()
