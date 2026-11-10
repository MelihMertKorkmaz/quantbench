"""EXL2 pipeline with ExLlamaV2 0.3.2: one measurement pass per calibration set, then one compile per bpw.

Run from the repo root (any venv; the converter itself runs in .venv-exl2):
  .venv/bin/python -m quantize.exl2 measure --size 14b --calib code_v1
  .venv/bin/python -m quantize.exl2 compile --size 14b --calib code_v1 --bpw 4.0 3.0
Add --dry-run to print the commands only. Existing outputs are skipped unless --force.

The converter calls sys.exit() on errors, which exits with code 0, so every step
checks that its output exists before writing the manifest.
"""
from __future__ import annotations

import argparse
import shutil
from pathlib import Path

from quantize.common import (CALIB_DIR, CUDA_ENV, HF_DIRS, MODELS_DIR, PY_EXL2, ROOT, WORK_DIR, append_manifest,
                             artifact_record, check_storage, exl2_level, model_name, n_params_from_hf, run_logged, weight_files)

# convert_exl2 through our launcher: SDPA causal-mask fix always, LM head by RTN with --qb-head-rtn (see that module).
# Models converted before 2026-10-27 ran without the mask fix and are invalid (docs/environment.md).
CONVERT = [PY_EXL2, "-m", "quantize.exl2_convert"]
HEAD_RTN = "--qb-head-rtn"
# Converter defaults, passed explicitly so they are in the logged command.
ROWS, LENGTH, MEASURE_ROWS, MEASURE_LENGTH, HEAD_BITS = 100, 2048, 16, 2048, 6


def exl2_dir(size: str) -> Path:
    return MODELS_DIR / "exl2" / size


def measurement_path(size: str, calib: str) -> Path:
    return exl2_dir(size) / f"qwc{size}-{calib}.measurement.json"


def compiled_dir(size: str, calib: str, bpw: float) -> Path:
    return exl2_dir(size) / model_name(size, "exl2", exl2_level(bpw), calib)


def _calib_args(calib: str) -> list:
    return ["-c", CALIB_DIR / calib / "calib.parquet", "-mr", MEASURE_ROWS, "-ml", MEASURE_LENGTH]


def measure(size: str, calib: str, dry_run: bool = False, force: bool = False) -> None:
    out = measurement_path(size, calib)
    if out.exists() and not force:
        print(f"skip (exists): {out.relative_to(ROOT)}")
        return
    work = WORK_DIR / f"exl2-qwc{size}-{calib}-measure"
    if not dry_run:
        out.parent.mkdir(parents=True, exist_ok=True)
    cmd = CONVERT + ["-i", HF_DIRS[size], "-o", work, "-nr", *_calib_args(calib), "-om", out]
    run_logged(cmd, out.stem, dry_run, cwd=ROOT, env=CUDA_ENV)
    if dry_run:
        return
    if not out.exists():
        raise FileNotFoundError(f"converter exited but {out} is missing; see logs/quantize/{out.stem}.log")
    append_manifest(artifact_record(out.stem, out, None, cmd, "exllamav2", format="exl2", size=size,
                                    kind="measurement", calib=calib, sdpa_mask_fix=True))
    shutil.rmtree(work, ignore_errors=True)


def compile_bpw(size: str, calib: str, bpws: list[float], dry_run: bool = False, force: bool = False,
                head_rtn: bool = False) -> None:
    meas = measurement_path(size, calib)
    if not meas.exists() and not dry_run:
        raise FileNotFoundError(f"run 'measure --size {size} --calib {calib}' first")
    for bpw in bpws:
        out = compiled_dir(size, calib, bpw)
        if out.exists() and weight_files(out) and not force:
            print(f"skip (exists): {out.relative_to(ROOT)}")
            continue
        work = WORK_DIR / f"exl2-{out.name}"
        extra = [HEAD_RTN] if head_rtn else []
        cmd = CONVERT + ["-i", HF_DIRS[size], "-o", work, "-nr", *_calib_args(calib),
                         "-r", ROWS, "-l", LENGTH, "-m", meas, "-b", bpw, "-hb", HEAD_BITS, "-cf", out, *extra]
        run_cmd = cmd
        if (work / "job_new.json").exists() and not force:
            # A stopped compile keeps its job file and finished layers: continue it (all args are in the job).
            # The manifest still records the full command above.
            print(f"resuming interrupted job in {work.relative_to(ROOT)}")
            run_cmd = CONVERT + ["-o", work, "-res", *extra]
        run_logged(run_cmd, out.name, dry_run, cwd=ROOT, env=CUDA_ENV)
        if dry_run:
            continue
        if not weight_files(out):
            raise FileNotFoundError(f"converter exited but {out} has no weights; see logs/quantize/{out.name}.log")
        append_manifest(artifact_record(out.name, out, n_params_from_hf(HF_DIRS[size]), cmd, "exllamav2",
                                        format="exl2", size=size, level=exl2_level(bpw), target_bpw=bpw,
                                        head_bits=HEAD_BITS, head_method="rtn" if head_rtn else "gptq",
                                        calib=calib, sdpa_mask_fix=True))
        shutil.rmtree(work, ignore_errors=True)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    for name in ("measure", "compile"):
        p = sub.add_parser(name)
        p.add_argument("--size", required=True, choices=sorted(HF_DIRS))
        p.add_argument("--calib", required=True)
        p.add_argument("--dry-run", action="store_true")
        p.add_argument("--force", action="store_true")
    sub.choices["compile"].add_argument("--bpw", type=float, nargs="+", required=True)
    sub.choices["compile"].add_argument("--head-rtn", action="store_true",
                                        help="quantize the LM head by RTN (GPTQ head does not fit 12 GB for 14B)")
    a = ap.parse_args()
    if not a.dry_run:
        check_storage()
    if a.cmd == "measure":
        measure(a.size, a.calib, a.dry_run, a.force)
    else:
        compile_bpw(a.size, a.calib, a.bpw, a.dry_run, a.force, a.head_rtn)


if __name__ == "__main__":
    main()
