"""Shared helpers for the quantization scripts.

Standard library only: this module is imported from all three venvs
(.venv for GGUF, .venv-exl2 for EXL2, .venv-awq for AWQ).
"""
from __future__ import annotations

import datetime as dt
import hashlib
import json
import math
import os
import shlex
import shutil
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
LLAMA_DIR = ROOT / "tools" / "llama.cpp"
LLAMA_BIN = LLAMA_DIR / "build" / "bin"
PY_MAIN = ROOT / ".venv" / "bin" / "python"
PY_EXL2 = ROOT / ".venv-exl2" / "bin" / "python"
PY_AWQ = ROOT / ".venv-awq" / "bin" / "python"
CALIB_DIR = ROOT / "data" / "calib"
MODELS_DIR = ROOT / "models"
WORK_DIR = ROOT / "work"
LOG_DIR = ROOT / "logs" / "quantize"
MANIFEST = MODELS_DIR / "manifest.jsonl"

HF_DIRS = {
    "0.5b": MODELS_DIR / "hf" / "Qwen2.5-Coder-0.5B-Instruct",   # pipeline smoke test only
    "3b": MODELS_DIR / "hf" / "Qwen2.5-Coder-3B-Instruct",
    "7b": MODELS_DIR / "hf" / "Qwen2.5-Coder-7B-Instruct",
    "14b": MODELS_DIR / "hf" / "Qwen2.5-Coder-14B-Instruct",
}

WEIGHT_SUFFIXES = (".gguf", ".safetensors", ".kld")

# Final models live on the Windows NTFS partition (docs/environment.md, "Storage").
# models/{gguf,exl2,awq} and large models/hf/<model> entries are symlinks into it.
# Scratch files (BF16 GGUF, KLD logits, EXL2/AWQ work dirs) stay on ext4 in WORK_DIR.
STORE = Path(os.environ.get("QB_STORE", "/mnt/winssd/quantbench"))
STORE_LINKS = [MODELS_DIR / d for d in ("gguf", "exl2", "awq")]


def mount_root(path: Path) -> Path:
    """The mount point that holds path (path itself need not exist)."""
    p = Path(os.path.abspath(path))
    while not os.path.ismount(p):
        p = p.parent
    return p


def store_links() -> list[Path]:
    return [*STORE_LINKS, *sorted(p for p in (MODELS_DIR / "hf").glob("*") if p.is_symlink())]


def check_storage(links: list[Path] | None = None, repo_root: Path = ROOT) -> None:
    """Fail before writing if a model dir links into the store but the store is not mounted.

    An unmounted mountpoint is an empty dir on the root filesystem, so the writes
    would silently fill ext4 instead.
    """
    for link in store_links() if links is None else links:
        if not link.is_symlink():
            continue
        target = link.resolve()
        if mount_root(target) == mount_root(repo_root):
            raise RuntimeError(f"{link} -> {target} is on the repo filesystem: is the store mounted? "
                               f"(sudo mount {mount_root(STORE.parent)})")
        if not target.is_dir():
            raise RuntimeError(f"{link} -> {target} does not exist")


def free_gb(path: Path) -> float:
    p = Path(path).resolve()
    while not p.exists():
        p = p.parent
    return shutil.disk_usage(p).free / 1e9


def storage_report() -> str:
    places = {"ext4 (repo, work/)": ROOT, **{str(l.relative_to(ROOT)): l for l in store_links()}}
    seen, lines = set(), []
    for label, p in places.items():
        root = mount_root(p.resolve())
        if root not in seen:
            seen.add(root)
            lines.append(f"{label}: {free_gb(p):.0f} GB free on {root}")
    return "; ".join(lines)


def sha256_file(path: Path, bufsize: int = 1 << 24) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while chunk := f.read(bufsize):
            h.update(chunk)
    return h.hexdigest()


def weight_files(path: Path) -> list[Path]:
    """The files that hold weights: the file itself, or the weight files in a model dir."""
    path = Path(path)
    if path.is_file():
        return [path]
    return sorted(p for p in path.rglob("*") if p.is_file() and p.suffix in WEIGHT_SUFFIXES)


def weight_bytes(path: Path) -> int:
    return sum(p.stat().st_size for p in weight_files(path))


def safetensors_numel(path: Path) -> int:
    """Number of elements in a .safetensors file, read from its JSON header (no weights loaded)."""
    with open(path, "rb") as f:
        header_len = int.from_bytes(f.read(8), "little")
        header = json.loads(f.read(header_len))
    return sum(math.prod(t["shape"]) for k, t in header.items() if k != "__metadata__")


def n_params_from_hf(hf_dir: Path) -> int:
    """Parameter count of an unquantized HF checkpoint (file sizes would also count the headers)."""
    return sum(safetensors_numel(p) for p in sorted(Path(hf_dir).glob("*.safetensors")))


def measured_bpw(n_bytes: int, n_params: int) -> float:
    """Effective bits per weight of a stored model."""
    return n_bytes * 8 / n_params


def model_name(size: str, fmt: str, level: str, calib: str | None = None, imatrix: bool = False) -> str:
    """qwc{size}-{fmt}-{level}[-im]-{calib|nocal}, e.g. qwc14b-gguf-Q3_K_M-im-code_v1."""
    if fmt not in ("gguf", "exl2", "awq"):
        raise ValueError(f"unknown format {fmt}")
    if imatrix and fmt != "gguf":
        raise ValueError("imatrix only applies to gguf")
    if imatrix and not calib:
        raise ValueError("imatrix needs a calibration set")
    if fmt in ("exl2", "awq") and not calib:
        raise ValueError(f"{fmt} always uses calibration data")
    parts = [f"qwc{size}", fmt, level]
    if imatrix:
        parts.append("im")
    parts.append(calib or "nocal")
    return "-".join(parts)


def exl2_level(bpw: float) -> str:
    return f"{float(bpw):.1f}bpw"


# Less CUDA fragmentation: the 14B EXL2 compile hit OOM on the LM head with 1.4 GiB reserved but unused.
CUDA_ENV = {"PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True"}


def run_logged(cmd: list, log_name: str, dry_run: bool = False, cwd: Path | None = None,
               env: dict | None = None) -> None:
    """Print the command, then run it with output shown and copied to logs/quantize/<log_name>.log.

    env: extra environment variables, added to the current environment and logged.
    """
    cmd = [str(c) for c in cmd]
    shown = " ".join(f"{k}={v}" for k, v in (env or {}).items())
    print("$ " + (shown + " " if shown else "") + shlex.join(cmd), flush=True)
    if dry_run:
        return
    LOG_DIR.mkdir(parents=True, exist_ok=True)
    log_path = LOG_DIR / f"{log_name}.log"
    with open(log_path, "a") as log:
        log.write(f"\n# {now_iso()}\n$ {(shown + ' ') if shown else ''}{shlex.join(cmd)}\n")
        proc = subprocess.Popen(cmd, cwd=cwd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, bufsize=1,
                                env={**os.environ, **(env or {})})
        for line in proc.stdout:
            print(line, end="", flush=True)
            log.write(line)
        code = proc.wait()
        log.write(f"# exit {code}\n")
    if code != 0:
        raise subprocess.CalledProcessError(code, cmd)


def now_iso() -> str:
    return dt.datetime.now().astimezone().isoformat(timespec="seconds")


def tool_version(tool: str) -> str:
    if tool == "llama.cpp":
        return subprocess.run(["git", "-C", str(LLAMA_DIR), "rev-parse", "HEAD"],
                              capture_output=True, text=True, check=True).stdout.strip()
    python, package = {"exllamav2": (PY_EXL2, "exllamav2"), "llmcompressor": (PY_AWQ, "llmcompressor")}[tool]
    out = subprocess.run([str(python), "-c", f"import importlib.metadata as m; print(m.version('{package}'))"],
                         capture_output=True, text=True, check=True)
    return out.stdout.strip()


def artifact_record(name: str, path: Path, n_params: int | None, cmd: list, tool: str, **extra) -> dict:
    """Manifest entry for one produced file or model dir: size, measured bpw, SHA256 of each weight file.

    n_params=None for non-model artifacts (imatrix, KLD logits): bpw is then not recorded.
    """
    path = Path(path)
    files = weight_files(path)
    n_bytes = sum(p.stat().st_size for p in files)
    base = path if path.is_dir() else path.parent
    return {
        "name": name,
        "path": str(path.relative_to(ROOT)) if path.is_relative_to(ROOT) else str(path),
        "bytes": n_bytes,
        "n_params": n_params,
        "measured_bpw": round(measured_bpw(n_bytes, n_params), 4) if n_params else None,
        "sha256": {str(p.relative_to(base)): sha256_file(p) for p in files},
        "tool": tool,
        "tool_version": tool_version(tool),
        "cmd": shlex.join(str(c) for c in cmd),
        "created": now_iso(),
        **extra,
    }


def append_manifest(record: dict, manifest: Path = MANIFEST) -> None:
    manifest.parent.mkdir(parents=True, exist_ok=True)
    with open(manifest, "a") as f:
        f.write(json.dumps(record) + "\n")
    bpw = record.get("measured_bpw")
    print(f"manifest: {record['name']} {record['bytes'] / 1e9:.2f} GB" + (f", {bpw:.3f} bpw" if bpw else ""))
