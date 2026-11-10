import pytest

from quantize import gguf


def test_override_variant_name_and_command(capsys):
    gguf.quant("3b", ["Q3_K_M"], "code_v1", dry_run=True, force=True, tensor_types=[r"blk\.1\.ffn_gate=q8_0"], tag="g1q8")
    line = capsys.readouterr().out
    assert "qwc3b-gguf-Q3_K_M-g1q8-im-code_v1.gguf" in line
    assert r"--tensor-type 'blk\.1\.ffn_gate=q8_0'" in line or r"--tensor-type blk\.1\.ffn_gate=q8_0" in line


def test_plain_name_unchanged():
    assert gguf.quant_path("7b", "Q2_K").name == "qwc7b-gguf-Q2_K-nocal.gguf"
    assert gguf.quant_path("7b", "Q2_K", "code_v1").name == "qwc7b-gguf-Q2_K-im-code_v1.gguf"


@pytest.mark.parametrize("kw", [{"tag": "g1q8"}, {"tensor_types": ["x=q8_0"]}])
def test_override_needs_tag_and_types(kw):
    with pytest.raises(ValueError):
        gguf.quant("3b", ["Q3_K_M"], dry_run=True, **kw)
