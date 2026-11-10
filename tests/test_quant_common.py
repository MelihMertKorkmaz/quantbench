import json
from pathlib import Path

import pytest

from quantize import common


def test_model_name_gguf_plain_and_imatrix():
    assert common.model_name("14b", "gguf", "Q4_K_M") == "qwc14b-gguf-Q4_K_M-nocal"
    assert common.model_name("14b", "gguf", "Q3_K_M", "code_v1", imatrix=True) == "qwc14b-gguf-Q3_K_M-im-code_v1"


def test_model_name_exl2_awq():
    assert common.model_name("7b", "exl2", common.exl2_level(3), "code_v1") == "qwc7b-exl2-3.0bpw-code_v1"
    assert common.model_name("3b", "awq", "w4g128", "wiki_v1") == "qwc3b-awq-w4g128-wiki_v1"


@pytest.mark.parametrize("kwargs", [
    dict(size="7b", fmt="exl2", level="4.0bpw"),                      # exl2 without calib
    dict(size="7b", fmt="awq", level="w4g128", calib="code_v1", imatrix=True),
    dict(size="7b", fmt="gguf", level="Q2_K", imatrix=True),           # imatrix without calib
    dict(size="7b", fmt="onnx", level="int8"),
])
def test_model_name_rejects_invalid(kwargs):
    with pytest.raises(ValueError):
        common.model_name(**kwargs)


def test_measured_bpw():
    # 14B Q4_K_M from bartowski: 8.99 GB over 14.77e9 params is ~4.87 bpw, not 4.
    assert common.measured_bpw(8_990_000_000, 14_770_033_664) == pytest.approx(4.869, abs=1e-3)
    assert common.measured_bpw(2 * 1000, 1000) == 16


def _fake_safetensors(path, shapes):
    header = {f"t{i}": {"dtype": "BF16", "shape": s, "data_offsets": [0, 0]} for i, s in enumerate(shapes)}
    header["__metadata__"] = {"format": "pt"}
    raw = json.dumps(header).encode()
    path.write_bytes(len(raw).to_bytes(8, "little") + raw)


def test_n_params_from_hf_reads_headers_not_file_size(tmp_path):
    _fake_safetensors(tmp_path / "model-00001-of-00002.safetensors", [[4, 8], [8]])
    _fake_safetensors(tmp_path / "model-00002-of-00002.safetensors", [[3, 5, 2]])
    assert common.n_params_from_hf(tmp_path) == 32 + 8 + 30


@pytest.mark.parametrize("size, expected", [("14b", 14_770_033_664), ("0.5b", 494_032_768)])  # HF API values
def test_n_params_from_hf_real(size, expected):
    hf = common.HF_DIRS[size]
    if not hf.exists():
        pytest.skip(f"{size} checkpoint not on disk")
    assert common.n_params_from_hf(hf) == expected


def test_weight_files_and_bytes(tmp_path):
    (tmp_path / "a.safetensors").write_bytes(b"x" * 10)
    (tmp_path / "b.safetensors").write_bytes(b"x" * 5)
    (tmp_path / "config.json").write_text("{}")
    assert [p.name for p in common.weight_files(tmp_path)] == ["a.safetensors", "b.safetensors"]
    assert common.weight_bytes(tmp_path) == 15
    assert common.weight_bytes(tmp_path / "a.safetensors") == 10


def test_sha256_file(tmp_path):
    f = tmp_path / "x.bin"
    f.write_bytes(b"abc")
    assert common.sha256_file(f) == "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad"


def test_run_logged_dry_run_prints_and_does_not_run(tmp_path, capsys):
    marker = tmp_path / "ran"
    common.run_logged(["touch", marker], "test", dry_run=True)
    assert not marker.exists()
    assert f"$ touch {marker}" in capsys.readouterr().out


def test_run_logged_runs_and_raises(tmp_path, monkeypatch):
    monkeypatch.setattr(common, "LOG_DIR", tmp_path)
    common.run_logged(["echo", "hello"], "ok")
    assert "hello" in (tmp_path / "ok.log").read_text()
    with pytest.raises(Exception):
        common.run_logged(["false"], "fail")


def test_append_manifest(tmp_path):
    m = tmp_path / "manifest.jsonl"
    rec = {"name": "x", "bytes": 2e9, "measured_bpw": 4.5}
    common.append_manifest(rec, m)
    common.append_manifest(rec, m)
    lines = m.read_text().splitlines()
    assert len(lines) == 2 and json.loads(lines[0])["name"] == "x"


def test_check_storage_accepts_plain_dirs_and_rejects_unmounted_store(tmp_path, monkeypatch):
    plain = tmp_path / "gguf"
    plain.mkdir()
    common.check_storage([plain])                          # not a link: nothing to check

    target = tmp_path / "store" / "exl2"
    target.mkdir(parents=True)
    link = tmp_path / "exl2"
    link.symlink_to(target)
    # Store on the same filesystem as the repo = the NTFS partition is not mounted.
    monkeypatch.setattr(common, "mount_root", lambda p: Path("/"))
    with pytest.raises(RuntimeError, match="is the store mounted"):
        common.check_storage([link], repo_root=tmp_path)
    # Store on its own mount: fine.
    monkeypatch.setattr(common, "mount_root", lambda p: Path("/mnt/x") if "store" in str(p) else Path("/"))
    common.check_storage([link], repo_root=tmp_path)
    # Mounted, but the target dir is gone.
    target.rmdir()
    with pytest.raises(RuntimeError, match="does not exist"):
        common.check_storage([link], repo_root=tmp_path)


def test_mount_root_of_missing_path():
    assert common.mount_root(Path("/definitely/not/here")) == Path("/")
