r"""GGUF pipeline with llama.cpp: HF -> BF16 GGUF -> imatrix -> llama-quantize.

Run from the repo root in the main venv:
  .venv/bin/python -m quantize.gguf convert  --size 14b
  .venv/bin/python -m quantize.gguf imatrix  --size 14b --calib code_v1
  .venv/bin/python -m quantize.gguf quant    --size 14b --types Q4_K_M Q3_K_M Q2_K [--imatrix code_v1]
                                             [--tensor-type 'blk\.1\.ffn_gate=q8_0' --tag g1q8]
  .venv/bin/python -m quantize.gguf kld-base --size 14b --text code_heldout
Add --dry-run to print the commands only. Existing outputs are skipped unless --force.
"""
from __future__ import annotations

import argparse
from pathlib import Path

from quantize.common import (CALIB_DIR, HF_DIRS, LLAMA_BIN, LLAMA_DIR, MODELS_DIR, PY_MAIN, ROOT, WORK_DIR,
                             append_manifest, artifact_record, check_storage, model_name, n_params_from_hf,
                             run_logged)

EVAL_DIR = ROOT / "data" / "eval_text"
IMATRIX_CTX = 512     # imatrix chunk length; the calib stream is 512 chunks of this
KLD_CTX = 512         # same context for every config


def gguf_dir(size: str) -> Path:
    return MODELS_DIR / "gguf" / size


def scratch_dir(size: str) -> Path:
    """ext4 scratch for the BF16 GGUF and KLD logits: large, regenerable, deleted after use."""
    return WORK_DIR / "gguf" / size


def bf16_path(size: str) -> Path:
    return scratch_dir(size) / f"{model_name(size, 'gguf', 'BF16')}.gguf"


def imatrix_path(size: str, calib: str) -> Path:
    return gguf_dir(size) / f"qwc{size}-{calib}.imatrix.gguf"


def quant_level(qtype: str, tag: str | None = None) -> str:
    """Level part of the name; a tag marks per-tensor type overrides, e.g. Q3_K_M-g1q8."""
    return f"{qtype}-{tag}" if tag else qtype


def quant_path(size: str, qtype: str, imatrix: str | None = None, tag: str | None = None) -> Path:
    level = quant_level(qtype, tag)
    return gguf_dir(size) / f"{model_name(size, 'gguf', level, imatrix, imatrix=bool(imatrix))}.gguf"


def kld_base_path(size: str, text: str) -> Path:
    return scratch_dir(size) / "kld" / f"qwc{size}-BF16-{text}-c{KLD_CTX}.kld"


def _skip(out: Path, force: bool) -> bool:
    if out.exists() and not force:
        print(f"skip (exists): {out.relative_to(ROOT)}")
        return True
    return False


def _finish(out: Path, name: str, size: str, cmd: list, dry_run: bool, model: bool = True, **extra) -> None:
    if dry_run:
        return
    if not out.exists():
        raise FileNotFoundError(f"tool exited 0 but {out} is missing")
    n_params = n_params_from_hf(HF_DIRS[size]) if model else None
    append_manifest(artifact_record(name, out, n_params, cmd, "llama.cpp", format="gguf", size=size, **extra))


def convert(size: str, dry_run: bool = False, force: bool = False) -> None:
    out = bf16_path(size)
    if _skip(out, force):
        return
    if not dry_run:
        out.parent.mkdir(parents=True, exist_ok=True)
    # Source weights are BF16, so --outtype bf16 is lossless (F16 has a smaller exponent range).
    cmd = [PY_MAIN, LLAMA_DIR / "convert_hf_to_gguf.py", HF_DIRS[size], "--outtype", "bf16", "--outfile", out]
    run_logged(cmd, out.stem, dry_run)
    _finish(out, out.stem, size, cmd, dry_run, level="BF16", calib=None, imatrix=False)


def imatrix(size: str, calib: str, ngl: str = "auto", dry_run: bool = False, force: bool = False) -> None:
    out = imatrix_path(size, calib)
    if _skip(out, force):
        return
    if not dry_run:
        out.parent.mkdir(parents=True, exist_ok=True)
    text = CALIB_DIR / calib / "calib.txt"
    # Plain-text corpus, so no --parse-special. -ngl auto with --fit (default on) fills the free VRAM.
    cmd = [LLAMA_BIN / "llama-imatrix", "-m", bf16_path(size), "-f", text, "-o", out,
           "-c", IMATRIX_CTX, "-ngl", ngl]
    run_logged(cmd, out.stem, dry_run)
    _finish(out, out.stem, size, cmd, dry_run, model=False, kind="imatrix", calib=calib)


def quant(size: str, types: list[str], imatrix_calib: str | None = None, dry_run: bool = False,
          force: bool = False, tensor_types: list[str] | None = None, tag: str | None = None) -> None:
    """tensor_types: llama-quantize --tensor-type overrides (regex=type) on top of the mix; they need a tag
    so the file name differs from the standard mix."""
    if bool(tensor_types) != bool(tag):
        raise ValueError("--tensor-type and --tag go together")
    for qtype in types:
        out = quant_path(size, qtype, imatrix_calib, tag)
        if _skip(out, force):
            continue
        if not dry_run:
            out.parent.mkdir(parents=True, exist_ok=True)
        cmd = [LLAMA_BIN / "llama-quantize"]
        if imatrix_calib:
            cmd += ["--imatrix", imatrix_path(size, imatrix_calib)]
        for tt in tensor_types or []:
            cmd += ["--tensor-type", tt]
        cmd += [bf16_path(size), out, qtype]
        run_logged(cmd, out.stem, dry_run)
        _finish(out, out.stem, size, cmd, dry_run, level=quant_level(qtype, tag), calib=imatrix_calib,
                imatrix=bool(imatrix_calib), tensor_types=tensor_types or None)


def kld_base(size: str, text: str, chunks: int = 50, ngl: str = "auto", dry_run: bool = False,
             force: bool = False) -> None:
    """Save BF16 reference log-probs for KL divergence. Do this before deleting the BF16 GGUF.

    Size: (KLD_CTX/2 - 1) scored tokens per chunk x ~152k vocab x 2 bytes = ~77.6 MB per chunk.
    """
    out = kld_base_path(size, text)
    if _skip(out, force):
        return
    if not dry_run:
        out.parent.mkdir(parents=True, exist_ok=True)
    cmd = [LLAMA_BIN / "llama-perplexity", "-m", bf16_path(size), "-f", EVAL_DIR / f"{text}.txt",
           "-c", KLD_CTX, "--chunks", chunks, "-ngl", ngl, "--kl-divergence-base", out]
    run_logged(cmd, out.stem, dry_run)
    _finish(out, out.stem, size, cmd, dry_run, model=False, kind="kld_base", text=text, chunks=chunks)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    for name in ("convert", "imatrix", "quant", "kld-base"):
        p = sub.add_parser(name)
        p.add_argument("--size", required=True, choices=sorted(HF_DIRS))
        p.add_argument("--dry-run", action="store_true")
        p.add_argument("--force", action="store_true", help="overwrite existing outputs")
        if name in ("imatrix", "kld-base"):
            p.add_argument("--ngl", default="auto", help="GPU layers: number, auto or all")
    sub.choices["imatrix"].add_argument("--calib", required=True)
    sub.choices["quant"].add_argument("--types", nargs="+", required=True)
    sub.choices["quant"].add_argument("--imatrix", dest="imatrix_calib", help="calibration set of the imatrix")
    sub.choices["quant"].add_argument("--tensor-type", dest="tensor_types", action="append",
                                      help="llama-quantize override regex=type (repeatable), needs --tag")
    sub.choices["quant"].add_argument("--tag", help="name suffix of the level for override variants")
    sub.choices["kld-base"].add_argument("--text", required=True, help="file stem in data/eval_text/")
    sub.choices["kld-base"].add_argument("--chunks", type=int, default=50)
    a = ap.parse_args()
    if not a.dry_run:
        check_storage()

    if a.cmd == "convert":
        convert(a.size, a.dry_run, a.force)
    elif a.cmd == "imatrix":
        imatrix(a.size, a.calib, a.ngl, a.dry_run, a.force)
    elif a.cmd == "quant":
        quant(a.size, a.types, a.imatrix_calib, a.dry_run, a.force, a.tensor_types, a.tag)
    else:
        kld_base(a.size, a.text, a.chunks, a.ngl, a.dry_run, a.force)


if __name__ == "__main__":
    main()
