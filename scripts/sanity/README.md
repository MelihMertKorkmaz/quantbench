# Sanity checks for quantized models (not the benchmark)

Quick checks that a fresh quant loads, writes code and is numerically close to BF16.
The real evaluation (EvalPlus Pass@1, timing, VRAM) belongs to the harness.

| Script | Venv | What |
|---|---|---|
| `check_gguf.sh <size> [chunks]` | main | every GGUF quant of a size: greedy palindrome prompt + KLD to BF16 on each text in `work/gguf/<size>/kld/` |
| `check_14b_gguf.sh` | main | first 14B version of the above (code_heldout only), kept for the record |
| `check_14b_rest.sh` | all | KLD on `wiki_test`, EXL2 generation, AWQ generation (AWQ fails for 14B: see below) |
| `check_exl2.sh <size> [chunks]` | `.venv-exl2` | every EXL2 model of a size: greedy palindrome prompt + `ppl_exl2.py` on code_heldout and wiki_test |
| `gen_exl2.py <dir>` | `.venv-exl2` | greedy generation with ExLlamaV2 (`paged=False`, no flash-attn) |
| `gen_awq.py <dir> [offload_dir]` | `.venv-awq` | greedy generation in transformers (dequantizes to BF16; 7B needs `AWQ_GPU_MEM=2GiB`, which runs it on the CPU; 14B does not fit) |
| `check_awq_layers.py [size] [calib]` | `.venv-awq` | AWQ layer check on CPU: first, middle and last layer vs BF16 and plain RTN int4 (default 14b code_v1) |
| `ppl_exl2.py <dir> <text> [chunks]` | `.venv-exl2` | EXL2 perplexity with the llama-perplexity procedure (512-token chunks, second half scored), comparable to the GGUF numbers |

Every EXL2 script imports `quantize.exl2_patch` first. Without it ExLlamaV2 0.3.2 runs prefill with no causal mask
in this venv (no flash-attn), and every number is wrong. See `docs/environment.md`.

Results: 14B in `docs/learn/quantization_calibration.md` section 10 (EXL2 rows corrected in section 11), 7B in section 11.
