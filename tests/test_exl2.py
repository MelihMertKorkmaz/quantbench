"""EXL2 wrapper commands (dry run, no GPU and no exllamav2 needed)."""
from quantize import exl2


def test_compile_uses_patched_launcher(capsys, tmp_path, monkeypatch):
    monkeypatch.setattr(exl2, "measurement_path", lambda size, calib: tmp_path / "m.json")
    exl2.compile_bpw("14b", "code_v1", [3.0], dry_run=True, force=True, head_rtn=True)
    exl2.compile_bpw("7b", "code_v1", [3.0], dry_run=True, force=True)
    rtn, gptq = [l for l in capsys.readouterr().out.splitlines() if l.startswith("$")]
    assert "-m quantize.exl2_convert" in rtn and "-m quantize.exl2_convert" in gptq   # SDPA mask fix in both
    assert rtn.endswith("--qb-head-rtn") and "--qb-head-rtn" not in gptq


def test_measure_uses_patched_launcher(capsys):
    exl2.measure("7b", "wiki_v1", dry_run=True, force=True)
    assert "-m quantize.exl2_convert" in capsys.readouterr().out
