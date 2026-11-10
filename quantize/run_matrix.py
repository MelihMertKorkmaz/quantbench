"""Run every quantization job of one model config, in dependency order.

  .venv/bin/python -m quantize.run_matrix configs/quant/qwc14b.yaml --dry-run
  .venv/bin/python -m quantize.run_matrix configs/quant/qwc14b.yaml --only gguf

Order: BF16 GGUF -> imatrix per calib -> plain quants -> imatrix quants -> KLD reference logits,
then EXL2 (measure, compile), then AWQ. Each step skips outputs that already exist, so a
stopped run can be restarted with the same command. The BF16 GGUF is never deleted here.
"""
from __future__ import annotations

import argparse
import os
import shlex
import subprocess
import sys
from pathlib import Path

import yaml

from quantize.common import CUDA_ENV, PY_AWQ, PY_MAIN, check_storage, storage_report

STAGES = ("gguf", "exl2", "awq")


def jobs(cfg: dict) -> list[tuple[str, list[str]]]:
    """(stage, argv) for every step, in the order they must run."""
    size, out = cfg["size"], []
    g = cfg.get("gguf") or {}
    if g:
        out.append(("gguf", [PY_MAIN, "-m", "quantize.gguf", "convert", "--size", size]))
        for calib in g.get("imatrix") or {}:
            out.append(("gguf", [PY_MAIN, "-m", "quantize.gguf", "imatrix", "--size", size, "--calib", calib]))
        if g.get("plain"):
            out.append(("gguf", [PY_MAIN, "-m", "quantize.gguf", "quant", "--size", size, "--types", *g["plain"]]))
        for calib, types in (g.get("imatrix") or {}).items():
            out.append(("gguf", [PY_MAIN, "-m", "quantize.gguf", "quant", "--size", size,
                                 "--types", *types, "--imatrix", calib]))
        fix = g.get("fixed")      # same mixes with per-tensor overrides, named <level>-<tag>
        if fix:
            extra = ["--tag", fix["tag"]] + [x for tt in fix["tensor_types"] for x in ("--tensor-type", tt)]
            if fix.get("plain"):
                out.append(("gguf", [PY_MAIN, "-m", "quantize.gguf", "quant", "--size", size,
                                     "--types", *fix["plain"], *extra]))
            for calib, types in (fix.get("imatrix") or {}).items():
                out.append(("gguf", [PY_MAIN, "-m", "quantize.gguf", "quant", "--size", size,
                                     "--types", *types, "--imatrix", calib, *extra]))
        kld = g.get("kld_base")
        for text in (kld or {}).get("texts", []):
            out.append(("gguf", [PY_MAIN, "-m", "quantize.gguf", "kld-base", "--size", size,
                                 "--text", text, "--chunks", str(kld["chunks"])]))
    e = dict(cfg.get("exl2") or {})
    head_rtn = e.pop("head_rtn", False)
    for calib, bpws in e.items():
        out.append(("exl2", [PY_MAIN, "-m", "quantize.exl2", "measure", "--size", size, "--calib", calib]))
        out.append(("exl2", [PY_MAIN, "-m", "quantize.exl2", "compile", "--size", size, "--calib", calib,
                             "--bpw", *[str(b) for b in bpws]] + (["--head-rtn"] if head_rtn else [])))
    a = cfg.get("awq") or {}
    for calib in a.get("calib", []):
        argv = [PY_AWQ, "-m", "quantize.awq", "--size", size, "--calib", calib]
        if a.get("cpu_mem_gib"):
            argv += ["--cpu-mem-gib", str(a["cpu_mem_gib"])]
        elif a.get("cache_on_cpu"):
            argv += ["--cache-on-cpu"]
        out.append(("awq", argv))
    return [(stage, [str(x) for x in argv]) for stage, argv in out]


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("config", type=Path)
    ap.add_argument("--only", nargs="+", choices=STAGES, default=list(STAGES))
    ap.add_argument("--dry-run", action="store_true")
    a = ap.parse_args()
    cfg = yaml.safe_load(a.config.read_text())
    if not a.dry_run:
        check_storage()
    print(f"storage: {storage_report()}")

    todo = [(s, argv) for s, argv in jobs(cfg) if s in a.only]
    for i, (stage, argv) in enumerate(todo, 1):
        argv = argv + (["--dry-run"] if a.dry_run else [])
        print(f"\n=== [{i}/{len(todo)}] {stage}: {shlex.join(argv[1:])}", flush=True)
        env = {**os.environ, **CUDA_ENV} if stage == "awq" else None   # AWQ runs in-process, not via run_logged
        if subprocess.run(argv, env=env).returncode != 0:
            sys.exit(f"step {i} failed; fix it and rerun the same command (finished steps are skipped)")
    if not a.dry_run and "gguf" in a.only and cfg.get("gguf"):
        print("\nGGUF done. The BF16 GGUF and KLD logits are in work/gguf/ (ext4); delete them by hand once\n"
              "the KLD runs and any re-quantizing are finished.")


if __name__ == "__main__":
    main()
