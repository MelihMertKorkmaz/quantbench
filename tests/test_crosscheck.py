import json

from harness import crosscheck


def test_crosscheck_rows(tmp_path):
    (tmp_path / "llama_bench").mkdir()
    (tmp_path / "llama_bench/qwc3b-gguf-Q4_K_M-nocal.jsonl").write_text(
        json.dumps({"n_prompt": 512, "n_gen": 0, "avg_ts": 5120.0, "stddev_ts": 10.0}) + "\n"
        + json.dumps({"n_prompt": 0, "n_gen": 128, "avg_ts": 100.0, "stddev_ts": 1.0}) + "\n")
    (tmp_path / "speed_summary.csv").write_text(
        "artifact,backend,size,level,measured_bpw,decode_tps,ttft_ms\n"
        "qwc3b-gguf-Q4_K_M-nocal,llamacpp,3b,Q4_K_M,5.0,95.0,121.0\n"
        "qwc3b-exl2-4.0bpw-code_v1,exllamav2,3b,4.0bpw,5.9,150.0,50.0\n")
    (r,) = crosscheck.rows(tmp_path)
    assert (r["lb_pp_tps"], r["lb_tg_tps"], r["decode_diff_pct"]) == (5120.0, 100.0, -5.0)
    assert r["lb_ttft_ms"] == 110.0 and r["ttft_diff_pct"] == 10.0
