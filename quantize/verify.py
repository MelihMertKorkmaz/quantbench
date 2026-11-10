"""Re-hash the artifacts in models/manifest.jsonl and compare with the stored SHA256.

  .venv/bin/python -m quantize.verify                  # every artifact that is present
  .venv/bin/python -m quantize.verify --name qwc14b    # names containing "qwc14b"
  .venv/bin/python -m quantize.verify --sizes-only     # fast: compare file sizes only

Missing artifacts are listed but do not fail (BF16 GGUFs and KLD logits are deleted on purpose).
Exit code 1 if any present file does not match. Run it after moving files and after booting Windows.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from quantize.common import MANIFEST, ROOT, sha256_file


def latest_records(manifest: Path) -> dict[str, dict]:
    """One record per artifact name; a re-run (--force) replaces the earlier line."""
    out = {}
    for line in manifest.read_text().splitlines():
        if line.strip():
            rec = json.loads(line)
            out[rec["name"]] = rec
    return out


def check_record(rec: dict, root: Path = ROOT, sizes_only: bool = False) -> tuple[str, str]:
    """('ok' | 'missing' | 'mismatch', detail) for one manifest record."""
    path = root / rec["path"]
    if not path.exists():
        return "missing", str(path)
    base = path if path.is_dir() else path.parent
    total = 0
    for rel, digest in rec["sha256"].items():
        f = base / rel
        if not f.exists():
            return "mismatch", f"{rel} is missing"
        total += f.stat().st_size
        if not sizes_only and sha256_file(f) != digest:
            return "mismatch", f"{rel} SHA256 differs"
    if total != rec["bytes"]:
        return "mismatch", f"size {total} != {rec['bytes']}"
    return "ok", ""


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--name", default="", help="only names containing this text")
    ap.add_argument("--sizes-only", action="store_true")
    ap.add_argument("--manifest", type=Path, default=MANIFEST)
    a = ap.parse_args()

    counts = {"ok": 0, "missing": 0, "mismatch": 0}
    for name, rec in latest_records(a.manifest).items():
        if a.name not in name:
            continue
        status, detail = check_record(rec, sizes_only=a.sizes_only)
        counts[status] += 1
        print(f"{status.upper():8} {name:42} {rec['bytes'] / 1e9:7.2f} GB  {detail}", flush=True)
    print(f"\n{counts['ok']} ok, {counts['missing']} missing, {counts['mismatch']} mismatch"
          + (" (sizes only)" if a.sizes_only else ""))
    sys.exit(1 if counts["mismatch"] else 0)


if __name__ == "__main__":
    main()
