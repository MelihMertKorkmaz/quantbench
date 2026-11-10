# Environment record

Set up on 2026-10-22/23. Update this file whenever a version changes.

## Hardware
| Item | Value |
|---|---|
| Laptop | Lenovo 82WQ (Legion Pro 5 16IRX8 class) |
| CPU | Intel Core i9-13900HX, 32 threads |
| RAM | 31 GB + 8 GB swap |
| GPU | NVIDIA GeForce RTX 4080 Laptop, 12 GB GDDR6 (11.99 GB via NVML, ~11.8 GB visible to CUDA), PCIe 4.0 x16, VBIOS 95.04.3C.00.4C |
| GPU power limit | **80 W in every power profile** (Extreme included, measured 2026-10-31; 175 W is only the NVML maximum, Dynamic Boost not running). Speed runs require 80 W |
| Disk | NVMe, 243 GB root partition |

## Storage (set up 2026-10-25)
| Where | What | Free (2026-10-25) |
|---|---|---|
| ext4 root `/` (`nvme0n1p6`) | repo, venvs, data, results, logs, `models/manifest.jsonl`, `models/hf/` (14B, 0.5B), scratch in `work/` (BF16 GGUF, KLD logits, EXL2/AWQ work dirs) | 117 GB |
| NTFS Windows partition (`nvme0n1p2`, UUID `3CE08206E081C69C`) at `/mnt/winssd`, store `/mnt/winssd/quantbench` (= `C:\quantbench`, outside OneDrive) | all final models: `models/gguf`, `models/exl2`, `models/awq` are symlinks into it; 3B/7B HF checkpoints go to `quantbench/hf/` with a symlink in `models/hf/` | 308 GB |

fstab line (ntfs3 kernel driver, `nofail` so boot never blocks):
```
UUID=3CE08206E081C69C  /mnt/winssd  ntfs3  uid=1000,gid=1000,umask=022,iocharset=utf8,windows_names,prealloc,nofail,x-systemd.device-timeout=10s  0  0
```
Measured: NTFS direct read 5.8 GB/s, write 2.2 GB/s (ext4 6.6 / 4.4). `llama-bench` of the same GGUF from NTFS and ext4: same tok/s (weights sit in VRAM after load).
Rules: Windows hibernation and Fast Startup stay off (no `hiberfil.sys` today; Windows updates can turn Fast Startup back on). No venvs, git repos or Docker data on NTFS.
Every quantize command runs `check_storage()` first: if `/mnt/winssd` is not mounted, the links would point into an empty dir on ext4, so it stops.
After moving files or booting Windows: `.venv/bin/python -m quantize.verify` (re-hashes everything in the manifest).

## OS and drivers
| Item | Value |
|---|---|
| OS | Ubuntu 24.04.4 LTS, kernel 6.17.0-20-generic |
| NVIDIA driver | 580.126.09 at setup; **580.178.04 since 2026-10-27** (Ubuntu update with a reboot). Open kernel module, reports CUDA 13.0. Every harness result records the driver it ran on |
| PRIME mode | on-demand (hybrid). Keep fixed during all runs |
| CUDA toolkit | 12.8 (nvcc V12.8.93), `/usr/local/cuda-12.8`. Apt pin `/etc/apt/preferences.d/no-nvidia-cuda-repo-driver` blocks driver packages from the CUDA repo |
| gcc / cmake / ninja | 13.3.0 / 3.28.3 / 1.11.1 |
| Docker | docker-ce 29.9.2 (snap Docker removed; its data is in snap snapshot set 1) |
| NVIDIA Container Toolkit | 1.20.1, runtime `nvidia` registered in `/etc/docker/daemon.json` |

System setup script: `scripts/setup_system.sh` (run with sudo).

## Tools
| Tool | Version | Location |
|---|---|---|
| llama.cpp | commit `970b51ce7c9ba5fff0726c5e9994f1c2f0e4eedc` (2026-10-22), version 0.7.0-dev, CUDA, `CMAKE_CUDA_ARCHITECTURES=89` | `tools/llama.cpp/build/bin/` |
| OPA | 1.21.3, static binary, SHA256 `add7c9dc...b02b19a79` matched the release (binary reports build commit `fa9da828...-dirty`) | `~/.local/bin/opa` |
| uv | 0.13.5 | `~/.local/bin/uv` |
| hf CLI | huggingface_hub 2.2.0 | `~/.local/bin/hf` |
| EvalPlus Docker image | `ganler/evalplus:latest`, id `sha256:26b11809...aef4740` (built 2024-10-20) | Docker |
| Sandbox image | `quantbench/evalplus:0.4.0.dev2-qb2`, id `sha256:57f666ab...46e28718`, built offline from `harness/sandbox/Dockerfile`: the image above + two patches (`harness/sandbox/patch_evalplus.py`): EvalPlus 0.4.0.dev2 scores every correct HumanEval/32 solution as failed; and its non-daemon watchdog thread makes every `evalplus.evaluate` wait 20 s before exiting. qb1 (first patch only, id `sha256:9d56069a...227d05e5`) scored the gate runs; qb2 rescores them identically (2026-10-28) | Docker |
| Demo stack | FastAPI 0.161.0, uvicorn 0.54.0, Streamlit 1.66.1, Altair 6.3.0 (all in `requirements.txt`); `api/`, `dashboard/`, `scripts/demo.py` | `.venv` |
| BigCodeBench image | `bigcodebench/bigcodebench-evaluate:v0.1.9`, digest `sha256:94d961450ac2dd2e...b114135fb` (built 2024-08-02, 8.4 GB unpacked, Python 3.10.14, pandas 2.0.3, numpy 1.21.2, TensorFlow 2.11.1); runs Qwen's scorer from `third_party/qwen_bigcodebench` (commit 33bc6aa, fetched by `scripts/fetch_third_party.py`) | Docker |

Build command for llama.cpp:
```
cmake -B build -G Ninja -DGGML_CUDA=ON -DCMAKE_CUDA_ARCHITECTURES=89 -DCMAKE_BUILD_TYPE=Release
cmake --build build -j 28
```

## Python environments (all Python 3.12.15, managed by uv)
| Venv | Purpose | Key packages | Lock file |
|---|---|---|---|
| `.venv` | harness, EvalPlus, API, dashboard, tests, GGUF conversion | torch 2.11.0+cu128, transformers 5.20.2, evalplus 0.2.1, gguf 0.19.0 (editable from llama.cpp), pydantic 2.14.1, streamlit 1.66.1 | `requirements.txt` |
| `.venv-awq` | AWQ quantization | llmcompressor 0.14.0.1, torch 2.11.0+cu128, transformers 5.17.0 | `requirements-awq.txt` |
| `.venv-exl2` | EXL2 quantization and inference | exllamav2 0.3.2 (prebuilt cu128/torch2.9.0 wheel), torch 2.9.0+cu128 | `requirements-exl2.txt` |
| `.venv-vllm` | AWQ inference (harness worker) | vllm 0.31.0, torch 2.13.0 (CUDA 13.0 build, fine with driver 580), transformers 5.17.0, compressed-tensors 0.17.0. Marlin kernel for our W4A16 asymmetric checkpoints | `requirements-vllm.txt` |

Why three venvs: llm-compressor pins transformers 5.15 to 5.17; the exllamav2 wheel needs torch 2.9.0 exactly.
Recreate: `uv venv --python 3.12 .venv && VIRTUAL_ENV=.venv uv pip install -r requirements.txt` (same for the others).

## Models
| Model | HF revision | Files | Check |
|---|---|---|---|
| Qwen/Qwen2.5-Coder-0.5B-Instruct (BF16, smoke test only) | `ea3f2471cf1b1f0db85067f1ef93848e38e88c25` | 1 safetensors file, 0.99 GB, `models/hf/Qwen2.5-Coder-0.5B-Instruct/` | SHA256 matches HF LFS (`.sha256`, `.hub.txt`) |
| Qwen/Qwen2.5-Coder-7B-Instruct (original BF16) | `c03e6d358207e414f1eca0bb1891e29f1db0e242` | 4 safetensors shards, 15 GB, in the store (`quantbench/hf/`), symlink `models/hf/Qwen2.5-Coder-7B-Instruct` | all 4 shards match HF LFS SHA256 (`models/hf/Qwen2.5-Coder-7B-Instruct.sha256`, `.hub.txt`); tokenizer identical to 14B |
| Qwen/Qwen2.5-Coder-3B-Instruct (original BF16) | `488639f1ff808d1d3d0ba301aef8c11461451ec5` | 2 safetensors shards, 6.2 GB, in the store (`quantbench/hf/`), symlink `models/hf/Qwen2.5-Coder-3B-Instruct`; tied embedding and LM head | both shards match HF LFS SHA256 (`models/hf/Qwen2.5-Coder-3B-Instruct.sha256`, `.hub.txt`); tokenizer identical to 14B |
| Qwen/Qwen2.5-Coder-3B-Instruct-GGUF (official, comparison only) | `f74adce6aa16316c625447af059dbebe4983757c` | `q3_k_m` and `q2_k` only, in `quantbench/gguf/3b/official/`; made from AWQ-scaled weights (metadata `Instruct-AWQ`) | both match HF LFS SHA256 (`official.sha256` next to them); not in `models/manifest.jsonl` |
| Qwen/Qwen2.5-Coder-14B-Instruct (original BF16, not quantized) | `aedcc2d42b622764e023cf882b6652e646b95671` | 6 safetensors shards, 28 GB, `models/hf/Qwen2.5-Coder-14B-Instruct/` | all 6 shards match HF LFS SHA256 (`models/hf/Qwen2.5-Coder-14B-Instruct.sha256`, `.hub.txt`) |

## Calibration and eval data (built 2026-10-25 by `quantize/calib/build_calib.py`, seed 42)
| Dataset | Revision | Files | Use |
|---|---|---|---|
| bigcode/self-oss-instruct-sc2-exec-filter-50k (ODC-By) | `356bb069eee815daa6e23e9a282eeefe1490ad44` | `data/train-00000-of-00001.parquet` | code_v1 70%, held-out code |
| codeparrot/codeparrot-clean-valid (permissive files only) | `4db92d2ec0c1b4c41eeb439cfae16854511d9dcd` | `file-000000000054.json.gz` | code_v1 20%, held-out code |
| Salesforce/wikitext, wikitext-2-raw-v1 | `b08601e04326c79dfdd32d625aee71d232d685c3` | train, test parquet | code_v1 10%, wiki_v1, wiki_test |
| EvalPlus HumanEval+ v0.1.9 (164), MBPP+ v0.1.0 (399) | evalplus 0.2.1 defaults | `~/.cache/evalplus/`, pinned copy in `data/benchmarks/` | decontamination; benchmark (primary) |
| EvalPlus HumanEval+ v0.1.10 (164), MBPP+ v0.2.0 (378) | defaults of the `ganler/evalplus` image | copied from the image to `data/benchmarks/` (`SHA256SUMS`) | benchmark (secondary scoring) |
| BigCodeBench v0.1.0_hf full (1,140) and hard (148) | as vendored by Qwen (QwenLM/Qwen3-Coder @ 33bc6aa) | `data/benchmarks/bigcodebench_v0.1.0_hf_{full,hard}.json` (`SHA256SUMS`) | benchmark (core set) |

Raw downloads in `data/raw/`, outputs in `data/calib/{code_v1,wiki_v1}/` and `data/eval_text/`, each with a `manifest.json` (SHA256, mix, decontamination counts).
Tokenizer for counting: `models/hf/Qwen2.5-Coder-14B-Instruct/tokenizer.json`.

## Flag notes
- `llama-imatrix` now writes GGUF format by default (`imatrix.gguf`); `--output-format {gguf,dat}` selects. `-o` still works.
- `llama-perplexity --kl-divergence-base` and `--kl-divergence` exist as expected.
- `llama-bench` defaults: `-p 512 -n 128 -r 5 -ngl -1` (all layers).
- EXL2 converter: `python -m exllamav2.conversion.convert_exl2 -i -o -cf -b`, plus `-m` (reuse measurement) and `-c` (calibration parquet). The repo's `convert.py` is not shipped in the wheel; use the module.
- `convert_hf_to_gguf.py --outtype` accepts `f16` and `bf16`. Source weights are BF16.
- `convert_hf_to_gguf.py --outtype bf16` is used (source is BF16; lossless), not f16.
- `llama-imatrix` and `llama-perplexity`: `-ngl` defaults to `auto` and `--fit` to `on` (fills free VRAM).
- `convert_exl2` exits with code 0 on errors (`sys.exit()`); check outputs exist. Calibration rows are tokenized without special tokens.
- llm-compressor 0.14: `AWQModifier` is in `llmcompressor.modifiers.transform.awq`; pair with `QuantizationModifier(scheme="W4A16_ASYM")` (int4, group 128, asymmetric).
- AWQ output (compressed-tensors `pack-quantized`) runs dequantized to BF16 in transformers 5.17 (no int4 kernel). Use vLLM for AWQ VRAM/speed.
- `.venv-exl2` has no flash-attn: the EXL2 dynamic generator needs `paged=False`.
- **ExLlamaV2 0.3.2 SDPA causal-mask bug (found 2026-10-27).** Without flash-attn and xformers, `ExLlamaV2Attention._attn_torch` takes `if layer_idx in block_diag_layers or causal:` for every prefill, `get_block_diag_mask()` returns `None`, and SDPA runs with no mask (bidirectional attention). Same code on upstream master; the project is archived, so no fix is coming. Effect: prompt processing and the converter's forward passes (measurement, GPTQ calibration inputs) are wrong; 7B EXL2 8.0 bpw had PPL 4.49 on code vs 2.25 for BF16 (10 chunks). Fix: `quantize/exl2_patch.py` (drops `or causal`, so causal prefill uses `causal_lower_right`), imported by `quantize/exl2_convert.py` (all conversions) and `scripts/sanity/gen_exl2.py`; every EXL2 runner must import it. With it 7B 8.0 bpw has PPL 2.2533 vs BF16 2.2511. `cfg.no_sdpa=True` is no workaround: the matmul path overflows FP16 (PPL > 10^4). The 7B and 14B EXL2 models were reconverted with the fix on 2026-10-27; the old ones are kept in `models/exl2/_nomask_bug/` until deleted. The 0.5B smoke-test EXL2 models were not reconverted and must not be used for numbers.
- ExLlamaV2 0.3.2 cannot GPTQ-quantize the 14B LM head on 12 GB (needs ~12 GiB); `quantize/exl2_convert.py --qb-head-rtn` uses its built-in RTN head path instead (14B only).
- llm-compressor AWQ on 14B needs `AWQModifier(offload_device=cpu)` (activation cache in RAM); peak process RSS ~23 GB.
- AWQ 7B with only the cache on CPU was OOM-killed at layer 26/28 (2026-10-25, ~25 GB RSS + full swap). `cpu_mem_gib: 8` (weights over 8 GiB on disk) finished: process RAM + swap stayed at ~24 GB, 28 min per model, peak VRAM 6.8 GiB.
- `~/.local/bin/hf` points to a removed linuxbrew Python; use `.venv/bin/hf` (huggingface_hub 2.2.0). Run downloads with `set -o pipefail`.
- `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True` is set for EXL2 and AWQ runs (`quantize.common.CUDA_ENV`).
- mutmut needs `source_paths` in `setup.cfg`/`pyproject.toml` once `harness/` exists.

## Upstream status
- AutoAWQ archived (2025); we use llm-compressor.
- ExLlamaV2 archived; 0.3.2 (2025-07) is final. Successor ExLlamaV3 (future work).
