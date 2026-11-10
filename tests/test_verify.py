import json

from quantize import common, verify


def _record(tmp_path, name, path):
    files = common.weight_files(path)
    base = path if path.is_dir() else path.parent
    return {"name": name, "path": str(path.relative_to(tmp_path)), "bytes": sum(f.stat().st_size for f in files),
            "sha256": {str(f.relative_to(base)): common.sha256_file(f) for f in files}}


def test_verify_ok_missing_mismatch(tmp_path):
    f = tmp_path / "m.gguf"
    f.write_bytes(b"weights")
    d = tmp_path / "exl2"
    d.mkdir()
    (d / "a.safetensors").write_bytes(b"aa")
    recs = [_record(tmp_path, "file", f), _record(tmp_path, "dir", d)]
    assert [verify.check_record(r, tmp_path)[0] for r in recs] == ["ok", "ok"]

    (d / "a.safetensors").write_bytes(b"ab")                     # same size, different content
    assert verify.check_record(recs[1], tmp_path, sizes_only=True)[0] == "ok"
    assert verify.check_record(recs[1], tmp_path)[0] == "mismatch"
    f.unlink()
    assert verify.check_record(recs[0], tmp_path)[0] == "missing"


def test_latest_records_keeps_last_line(tmp_path):
    m = tmp_path / "manifest.jsonl"
    m.write_text(json.dumps({"name": "x", "bytes": 1}) + "\n" + json.dumps({"name": "x", "bytes": 2}) + "\n")
    assert verify.latest_records(m)["x"]["bytes"] == 2
