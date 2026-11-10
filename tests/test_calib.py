import json

import pytest
from tokenizers import Tokenizer

from quantize.calib import build_calib as bc


@pytest.fixture(scope="module")
def tok():
    if not bc.TOKENIZER.exists():
        pytest.skip("Qwen tokenizer not on disk")
    return Tokenizer.from_file(str(bc.TOKENIZER))


def n_tok(tok, text):
    return len(tok.encode(text, add_special_tokens=False).ids)


def test_format_instruct_has_no_special_tokens():
    doc = bc.format_instruct("  Write f.\n", "def f(): pass  ")
    assert doc == "### Instruction\nWrite f.\n\n### Response\ndef f(): pass"
    assert "<|" not in doc


def test_word_ngrams():
    assert bc.word_ngrams("a b c d", 3) == {("a", "b", "c"), ("b", "c", "d")}
    assert bc.word_ngrams("a b", 3) == set()


def test_is_contaminated_ignores_whitespace_layout():
    bench = bc.word_ngrams("def add(a, b):\n    return a + b", 4)
    assert bc.is_contaminated("x = 1\ndef   add(a,  b):  return a + b", bench, 4)
    assert not bc.is_contaminated("def mul(a, b): return a * b", bench, 4)


def test_wiki_articles_split_on_top_level_heading_only():
    rows = ["", " = A = \n", "", " text a \n", " = = Sub = = \n", " more a \n", " = B = \n", " text b \n"]
    arts = bc.wiki_articles(rows)
    assert len(arts) == 2
    assert arts[0].startswith("= A =") and "Sub" in arts[0]
    assert arts[1].startswith("= B =")


def test_cut_to_tokens(tok):
    text = "def f(x):\n    return x * 2\n" * 50
    cut = bc.cut_to_tokens(text, 37, tok)
    assert text.startswith(cut) and n_tok(tok, cut) == 37
    assert bc.cut_to_tokens("short", 100, tok) == "short"


def test_split_blocks_round_trip(tok):
    text = "import os\nprint('héllo wörld')\n" * 80
    blocks = bc.split_blocks(text, 64, tok)
    assert "".join(blocks) == text
    assert all(abs(n_tok(tok, b) - 64) <= 2 for b in blocks[:-1])


def test_stream_from_docs_rows_join_to_stream(tok):
    docs = [f"doc {i} " + "word " * 40 for i in range(20)]
    stream, rows = bc.stream_from_docs(docs, 300, tok)
    assert "".join(rows) == stream
    assert n_tok(tok, stream) == 300
    assert rows[0] == docs[0] + bc.SEP


def test_realized_mix(tok):
    rows = ["aaaa " * 50 + bc.SEP, "bbbb " * 50 + bc.SEP]
    mix = bc.realized_mix(rows, ["a", "b"], tok, {"all": 10_000, "first": 10})
    assert mix["first"] == {"a": 1.0, "b": 0.0}
    assert mix["all"]["a"] == pytest.approx(0.5, abs=0.05)


@pytest.mark.parametrize("name", ["code_v1", "wiki_v1"])
def test_built_corpus_is_consistent(tok, name):
    d = bc.CALIB_DIR / name
    if not (d / "manifest.json").exists():
        pytest.skip("corpus not built")
    import pandas as pd
    meta = json.loads((d / "manifest.json").read_text())
    text = (d / "calib.txt").read_text()
    rows = pd.read_parquet(d / "calib.parquet").text.tolist()
    blocks = [json.loads(line)["text"] for line in open(d / "calib_awq.jsonl")]
    assert "".join(rows) == text == "".join(blocks)       # one stream, three views
    assert meta["n_tokens"] == bc.TARGET_TOKENS
    for share, target in zip(meta["mix_realized"]["imatrix"].values(), meta["mix_target"].values()):
        assert share == pytest.approx(target, abs=0.01)


def test_normalize_newlines():
    assert bc.normalize_newlines("a\r\nb\rc\n") == "a\nb\nc\n"
