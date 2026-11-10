from harness import closeness

GGUF = ("KLD Q2_K-nocal code_heldout-c512 | Mean PPL(base) : 2.249633 ± 0.033403 | Mean PPL(Q) : 2.522604 ± 0.040223 "
        "| Mean KLD: 0.174169 ± 0.003570 | Same top p: 86.980 ± 0.298 %")
WIKI14 = ("WIKI KLD Q4_K_M-nocal | Mean PPL(base) : 7.464883 ± 0.174919 | Mean PPL(Q) : 7.546312 ± 0.177603 | "
          "Mean KLD: 0.013701 ± 0.000219 | Same top p: 94.000 ± 0.210 %")
CODE14 = "KLD Q4_K_M-nocal | Mean PPL(Q) : 2.183636 ± 0.031448 | Mean KLD: 0.003828 ± 0.000093 | Same top p: 97.890 ± 0.127 %"
EXL2 = ("KLD qwc14b-exl2-4.0bpw-code_v1 code_heldout-c512 | Mean PPL(base) : 2.180000 | Mean PPL(Q) : 2.197500 | "
        "Mean KLD: 0.006000 ± 0.000200 | Same top p: 97.500 ± 0.130 %")


def test_parse_line_formats():
    r = closeness.parse_line(GGUF)
    assert r == {"name": "Q2_K-nocal", "text": "code_heldout", "ppl_base": 2.249633, "ppl_q": 2.522604,
                 "kld": 0.174169, "kld_unc": 0.00357, "same_top": 86.98}
    assert closeness.parse_line(WIKI14)["text"] == "wiki_test"
    r = closeness.parse_line(CODE14)
    assert (r["name"], r["text"], r["ppl_base"], r["kld"]) == ("Q4_K_M-nocal", "code_heldout", None, 0.003828)
    assert closeness.parse_line("=== Q2_K-nocal") is None


def test_load_names_sizes_and_fills_base(tmp_path):
    (tmp_path / "kld").mkdir()
    (tmp_path / "check_14b_gguf.log").write_text(CODE14 + "\n")
    (tmp_path / "check_14b_rest.log").write_text(WIKI14 + "\n")
    (tmp_path / "kld/kld_exl2.log").write_text(EXL2.replace("qwc14b-", "") + "\n" + EXL2 + "\n")
    (tmp_path / "sanity_3b_official.log").write_text(
        "KLD official-q2_k code_heldout | Mean PPL(Q) : 2.386220 ± 0.0 | Mean KLD: 0.097 ± 0.001 | Same top p: 88.0 ± 0.3 %\n")
    rows = {(r["artifact"], r["text"]): r for r in closeness.load(tmp_path)}
    assert set(rows) == {("qwc14b-gguf-Q4_K_M-nocal", "code_heldout"), ("qwc14b-gguf-Q4_K_M-nocal", "wiki_test"),
                         ("qwc14b-exl2-4.0bpw-code_v1", "code_heldout"),
                         ("official-qwen2.5-coder-3b-instruct-q2_k", "code_heldout")}
    assert rows[("qwc14b-gguf-Q4_K_M-nocal", "code_heldout")]["ppl_base"] == 2.18    # from the EXL2 line
    assert rows[("qwc14b-exl2-4.0bpw-code_v1", "code_heldout")]["size"] == "14b"
    assert rows[("official-qwen2.5-coder-3b-instruct-q2_k", "code_heldout")]["ppl_base"] is None


def test_spearman():
    assert closeness.spearman([1, 2, 3, 4], [10, 20, 30, 40]) == 1.0
    assert closeness.spearman([1, 2, 3, 4], [4, 3, 2, 1]) == -1.0
    assert abs(closeness.spearman([1, 1, 2, 3], [1, 2, 3, 4]) - 0.9487) < 1e-4

