from pathlib import Path

import yaml

from quantize.run_matrix import jobs

CONFIGS = Path(__file__).resolve().parents[1] / "configs" / "quant"


def steps(name):
    return [" ".join(argv[2:]) for _, argv in jobs(yaml.safe_load((CONFIGS / name).read_text()))]


def test_14b_order_and_contents():
    s = steps("qwc14b.yaml")
    assert s[0] == "quantize.gguf convert --size 14b"
    assert s.index("quantize.gguf imatrix --size 14b --calib code_v1") < next(
        i for i, x in enumerate(s) if "--imatrix code_v1" in x)            # imatrix before its quants
    assert any(x.startswith("quantize.gguf kld-base") for x in s)
    assert s.index("quantize.exl2 measure --size 14b --calib code_v1") < s.index(
        "quantize.exl2 compile --size 14b --calib code_v1 --bpw 4.0 3.0 --head-rtn")
    assert s[-1] == "quantize.awq --size 14b --calib code_v1 --cpu-mem-gib 14"
    assert not any("head_rtn" in x for x in s)                             # option, not a calib set


def test_7b_has_all_ablations():
    s = steps("qwc7b.yaml")
    assert "quantize.gguf quant --size 7b --types Q3_K_M Q2_K --imatrix wiki_v1" in s
    assert "quantize.exl2 compile --size 7b --calib wiki_v1 --bpw 3.0 2.5" in s     # 7B head fits: GPTQ
    assert "quantize.awq --size 7b --calib wiki_v1 --cpu-mem-gib 8" in s           # RAM cap, disk offload


def test_3b_has_code_imatrix_and_gate_fix():
    s = steps("qwc3b.yaml")
    assert "quantize.gguf quant --size 3b --types Q3_K_M Q2_K --imatrix code_v1" in s
    fix = r"--tag g1q8 --tensor-type blk\.1\.ffn_gate=q8_0"
    assert f"quantize.gguf quant --size 3b --types Q3_K_M Q2_K {fix}" in s
    assert f"quantize.gguf quant --size 3b --types Q3_K_M Q2_K --imatrix code_v1 {fix}" in s
    assert not any("wiki_v1" in x for x in s)
