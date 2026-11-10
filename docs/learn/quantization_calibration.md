# Quantization and calibration: what you need to know

Written 2026-10-25 for this project. Every tool fact below was checked in the installed code
(llama.cpp commit 970b51c, exllamav2 0.3.2, llmcompressor 0.14.0.1), with file names given so you can look yourself.
Sections 1 to 5 are source material for report criterion 1.3 (algorithmic basis); section 6 is for 2.1 and 2.3.

---

## 0. The big picture: two axes

A model has two separate properties.

1. **Parameter count** (3B, 7B, 14B). How many weights the model has. It is fixed by training.
2. **Bits per weight** (16, 8, 4, ~3). How precisely each weight is stored. We choose it after training.

The memory needed for the weights is roughly

$$\text{bytes} \approx n_\text{params} \cdot \text{bpw} / 8$$

| 14B model | bpw | Size |
|---|---|---|
| BF16 (original) | 16 | 29.5 GB |
| Q8_0 | 8.5 | 15.7 GB |
| Q4_K_M | 4.87 (measured) | 9.0 GB |
| Q2_K | 3.12 (measured) | 5.8 GB |

The same 14.77 billion weights give many different files. Each file is one data point in our experiment:

| Models | Research question |
|---|---|
| Ladder Q8 to Q2 on one model | RQ1: where does Pass@1 break? RQ2: how do VRAM and speed change? |
| GGUF vs AWQ vs EXL2 at about 4 bits | RQ3a: does the algorithm matter at the same bit budget? |
| imatrix on/off, code vs wiki calibration | RQ3b: does code calibration reduce the low-bit loss? |
| 14B at 3 bits vs 7B at 8 bits | RQ4: same memory, bigger compressed model or smaller precise one? |
| 3B | Only size that runs at full BF16 on our GPU: clean speed baseline |

---

## 1. Affine (uniform) quantization

Take a group of $g$ weights $w_1 \dots w_g$. Store one scale $s$ and one zero point $z$ for the group,
and one small integer $q_i$ per weight:

$$q_i = \mathrm{clamp}\big(\mathrm{round}(w_i / s) + z,\; 0,\; 2^b - 1\big), \qquad \hat w_i = s\,(q_i - z)$$

- $b$ is the bit width (4 means 16 levels).
- Symmetric quantization sets $z = 0$ (signed $q$). Asymmetric keeps $z$ and fits a shifted range better.
- The rounding error $\hat w_i - w_i$ is at most $s/2$. A smaller group gives a tighter range, so a smaller $s$ and less error, but more scales to store.

**Why real bpw is more than $b$.** The scales cost bits too. Example, Q8_0 (`ggml/src/ggml-common.h`):
32 int8 values plus one FP16 scale = 34 bytes per 32 weights = **8.5 bpw**. This is why we always report *measured* bpw:

$$\text{bpw}_\text{measured} = \frac{\text{file bytes} \cdot 8}{n_\text{params}}$$

(`quantize/common.py: measured_bpw`).

Important: these methods quantize **weights only** (W4A16 = 4-bit weights, 16-bit activations). At inference the weights are
dequantized on the fly inside the matrix multiply kernel. The win is memory and memory bandwidth, not cheaper arithmetic.

---

## 2. GGUF k-quants (llama.cpp)

### 2.1 Super-blocks
K-quants use **super-blocks of 256 weights** (`QK_K = 256`). Inside, small blocks have their own scale (and min), and those scales
are themselves quantized to 4, 6 or 8 bits, with one FP16 scale per super-block for the scales. Two levels of scaling keep the
overhead small. From `ggml/src/ggml-common.h`:

| Type | Layout | Formula | Exact bpw |
|---|---|---|---|
| Q2_K | 16 blocks of 16, 4-bit scales and mins | $x = a\,q + b$ | 2.625 |
| Q3_K | 16 blocks of 16, 6-bit scales | $x = a\,q$ | 3.4375 |
| Q4_K | 8 blocks of 32, 6-bit scales and mins | $x = a\,q + b$ | 4.5 |
| Q5_K | 8 blocks of 32, 6-bit scales and mins | $x = a\,q + b$ | 5.5 |
| Q6_K | 16 blocks of 16, 8-bit scales | $x = a\,q$ | 6.5625 |
| Q8_0 | blocks of 32, FP16 scale | $x = d\,q$ | 8.5 |

### 2.2 Mixes: what the `_M` means
`Q4_K_M` is not "all tensors Q4_K". `llama-quantize` picks a type per tensor (`src/llama-quant.cpp`, `llama_tensor_get_type`).
For Qwen2.5 (separate q, k, v projections; GQA with 40 query heads and 8 KV heads, so `n_gqa = 5`):

| Tensor | Q2_K | Q3_K_M | Q4_K_M |
|---|---|---|---|
| `output.weight` (LM head) | Q6_K | Q6_K | Q6_K |
| `attn_v` | Q4_K (because `n_gqa >= 4`) | Q5_K in the first 2 layers, else Q4_K | Q6_K in "more bits" layers, else Q4_K |
| `ffn_down` | Q3_K | Q5_K in the first 1/16 layers, else Q4_K | Q6_K in "more bits" layers, else Q4_K |
| everything else | Q2_K | Q3_K | Q4_K |

"More bits" layers (`use_more_bits`): the first 1/8, the last 1/8, and every third layer in between.
For 48 layers that is 24 of 48. The idea: `attn_v` and `ffn_down` are the most sensitive matrices, and the first and last layers matter most.

This is why 14B Q2_K is really ~3.1 bpw, not 2.6. Plot by measured bpw.

`--pure` turns the mix off (all tensors one type). We do not use it. `--imatrix` changes *how* each tensor is rounded, not *which type* it gets,
so plain and imatrix files have the same size.

---

## 3. The importance matrix (imatrix)

### 3.1 What it collects
`llama-imatrix` runs the BF16 model over calibration text. For every weight matrix $W$ (shape out x in) it hooks the input
activations $x$ and accumulates, per input column $j$ (`tools/imatrix/imatrix.cpp`):

$$I_j = \frac{1}{N}\sum_{t=1}^{N} x_{t,j}^2$$

So $I_j$ says how strongly column $j$ of the weights is "used" on this kind of text.

### 3.2 Why that is the right weight
The output error of a matrix multiply caused by rounding is $(\hat W - W)x$. Its expected squared size, assuming roughly
independent activation channels, is

$$\mathbb{E}\,\|(\hat W - W)x\|^2 \approx \sum_{i,j} (\hat w_{ij} - w_{ij})^2\, \mathbb{E}[x_j^2] = \sum_{i,j} I_j\,(\hat w_{ij} - w_{ij})^2$$

So rounding errors in columns with large activations matter more. Without an imatrix, llama.cpp minimizes plain weighted
rounding error with a heuristic weight. With an imatrix, it minimizes the activation-weighted error.

### 3.3 Where it is used
In `ggml/src/ggml-quants.c` (`quantize_row_q4_K_impl` and friends), when choosing the scale and min of each block:

- without imatrix: $\omega_l = \bar\sigma + |w_l|$
- with imatrix: $\omega_l = I_l \cdot \sqrt{\sigma^2 + w_l^2}$, where $\sigma^2 = 2\,\overline{w^2}$ over the super-block

and the block parameters minimize $\sum_l \omega_l\,(w_l - a q_l - b)^2$.

### 3.4 Why calibration text matters here
$I_j$ depends on the text. Code activates different channels than Wikipedia English (indentation, brackets, identifiers).
If we calibrate on Wikipedia, the "important" columns are the English ones, and the code columns get rounded carelessly.
That is the hypothesis of our calibration ablation (RQ3b). Giagnorio et al. 2025 saw this effect for AQLM at 3 and 2 bits.

---

## 4. GPTQ and EXL2

### 4.1 GPTQ in one paragraph
GPTQ (Frantar et al., ICLR 2023) quantizes one weight matrix at a time, column by column, and after rounding each column it
*updates the not yet quantized columns* to cancel the error. Per row $w$ it minimizes $\|wX - \hat wX\|^2$, whose Hessian is
$H = 2XX^\top$ (X = calibration inputs). After rounding weight $q$:

$$\delta_F = -\frac{w_q - \mathrm{quant}(w_q)}{[H_F^{-1}]_{qq}}\,(H_F^{-1})_{:,q}$$

where $F$ is the set of remaining columns. Calibration data enters through $H$.

### 4.2 What EXL2 adds: mixed bit widths chosen by measurement
ExLlamaV2 uses a GPTQ-style quantizer (`exllamav2/conversion/adaptivegptq.py`) but lets every layer pick its own precision,
and even mixes bit widths inside one matrix (`bits_prop` in `qparams.py`). Conversion has two phases:

1. **Measurement pass** (`measure.py`). For every attention and MLP block it tries many quantization options and measures
   $$\text{accuracy} = 1 - \frac{1}{R}\sum_{r=1}^{R}\frac{\|Y_r^{q} - Y_r\|_F}{\|Y_r\|_F}$$
   on $R$ calibration rows ($Y$ = block output, $q$ = quantized). This is slow and is done **once per calibration set**.
   We keep it in `models/exl2/<size>/qwc<size>-<calib>.measurement.json`.
2. **Optimization + compile** (`optimize.py`). Given the target, the budget is `numel * target_bpw` bits. Simulated annealing
   picks one option per block to maximize accuracy within the budget. Then it quantizes and writes the model.
   This is fast, so we reuse one measurement for 8.0, 6.0, 4.0, 3.0 and 2.5 bpw.

Unlike GGUF, EXL2 hits any average bpw you ask for. The head (LM output) uses its own setting, `-hb 6` (default).

Tool trap we found: `convert_exl2.py` calls `sys.exit()` on errors, which exits with code 0. `quantize/exl2.py` therefore checks
that the measurement file or model weights exist before it writes the manifest.

---

## 5. AWQ

### 5.1 Idea
AWQ (Lin et al., MLSys 2024) observes that about 1% of weight channels are *salient*: they meet large activations.
Keeping them in FP16 would break the uniform format. Instead AWQ scales them **up** before quantization and scales the
activations **down** by the same factor, which leaves the FP result unchanged:

$$W x = (W\,\mathrm{diag}(s))\,(\mathrm{diag}(s)^{-1} x)$$

A larger weight has a smaller *relative* rounding error, so salient channels lose less. The $\mathrm{diag}(s)^{-1}$ is folded into
the previous layer (RMSNorm or a linear layer), so inference costs nothing extra.

### 5.2 Scale search
$$s^* = \arg\min_s \big\| Q(W\,\mathrm{diag}(s))\,(\mathrm{diag}(s)^{-1}X) - WX \big\|$$

The paper restricts $s = \bar{s}_X^{\,\alpha}$ ($\bar s_X$ = mean activation magnitude per channel) and grid searches $\alpha \in [0,1]$.
llm-compressor (`modifiers/transform/awq/base.py`, `_compute_best_scale`) uses `n_grid = 20` and, with `duo_scaling=True`,

$$s = \frac{\bar{|x|}^{\,\alpha}}{\bar{|w|}^{\,1-\alpha} + 10^{-4}}$$

normalized so $\sqrt{\max(s)\min(s)} = 1$, and picks the $\alpha$ with the lowest MSE of the block output.

### 5.3 Why AWQ needs little data
It only estimates one mean per channel, not a full Hessian. The paper uses 128 samples of 512 tokens. We use 256 x 512.

### 5.4 Our settings
`W4A16_ASYM` in compressed-tensors (`compressed_tensors/quantization/quant_scheme.py`): int4, group 128, asymmetric (zero point),
static. `lm_head` stays BF16. Output is a compressed-tensors checkpoint, loadable by transformers and vLLM.
AutoAWQ (the original tool) was archived in 2025; say in the report that we used llm-compressor.

---

## 6. Calibration data: what we built and why

### 6.1 Which methods use it
| Method | Uses calibration for | Our token budget |
|---|---|---|
| GGUF plain k-quants | nothing | 0 (label `nocal`) |
| GGUF + imatrix | per-column importance $I_j$ | all 262,144 tokens (512 chunks of 512) |
| EXL2 | measurement + GPTQ Hessian | measure 16 x 2048, quantize 100 x 2048 = 204,800 |
| AWQ | channel means + scale search | 256 x 512 = 131,072 |

### 6.2 One stream for all three tools
`quantize/calib/build_calib.py` builds **one token stream** and writes it in three views:
`calib.txt` (imatrix), `calib.parquet` (EXL2, one row per document), `calib_awq.jsonl` (AWQ, 512-token blocks).
The three views join back to exactly the same text (`tests/test_calib.py`). Each tool reads a prefix of the same stream,
so the comparison between formats is not confounded by different calibration texts.

### 6.3 Plain text, no chat template
The benchmark prompts use Qwen's chat template (`<|im_start|>` tokens). It would be natural to calibrate with that template too.
But EXL2's calibration tokenizer (`exllamav2/conversion/tokenize.py`) calls `tokenizer.encode(row)` *without* parsing special tokens,
while llama-imatrix (with `--parse-special`) and the HF tokenizer would parse them. The same text would become different
tokens in different tools. So we use plain text: `### Instruction ... ### Response ...`. This is a deliberate trade-off; mention it in the report.

### 6.4 The code_v1 mix
| Share (tokens) | Source | Why |
|---|---|---|
| 70% | `bigcode/self-oss-instruct-sc2-exec-filter-50k` (ODC-By): Python instructions with execution-validated answers | closest to HumanEval/MBPP: a task in English, then Python code |
| 20% | `codeparrot/codeparrot-clean-valid`: raw Python files, permissive licenses only, 1 to 12 KB, `line_max <= 1000`, `alpha_frac >= 0.25` | real repository code: imports, classes, longer files |
| 10% | WikiText-2 train | keeps general English; the model must still read the instructions |

Realized shares (from `data/calib/code_v1/manifest.json`): imatrix 70.2 / 19.3 / 10.4, AWQ prefix 70.9 / 19.3 / 9.7,
EXL2 prefix 72.2 / 18.5 / 9.3. The EXL2 measurement prefix is only 32k tokens, so it is noisier (68.4 / 26.2 / 5.4).

`wiki_v1` is 100% WikiText-2 train, same length: the "general text" calibration for the ablation.

Note: execution-validated does not mean correct. The first sample in the stream checks a point in a rectangle with a circle formula.
For calibration this does not matter: we need realistic activations, not correct answers.

### 6.5 Contamination
If calibration text contained HumanEval or MBPP solutions, a quantized model could look better for the wrong reason.
We drop any document that shares a **10-word sequence** (whitespace tokens) with any HumanEval+ (v0.1.9, 164 problems:
prompt, solution, tests) or MBPP+ (v0.1.0, 399 problems: prompt, solution, assertion) text.

Result: 6 of 608 examined instruct docs dropped, 0 of 51 raw Python files, 0 of 12 wiki articles; 0 of 140 held-out docs.
The matches were generic phrases such as "a function that takes a string as input and returns", not leaked solutions.
So the filter is conservative, and losing 1% costs nothing. This is a good honest sentence for the report.

### 6.6 Held-out texts for PPL and KL divergence
- `data/eval_text/code_heldout.txt`: 51,200 tokens (100 chunks of 512) of instruct and raw Python docs that are **not** in any calibration set.
  Code calibration should help most here.
- `data/eval_text/wiki_test.txt`: WikiText-2 test, the standard PPL text (298,939 tokens).

Measuring on both lets us see the trade: code calibration may improve code PPL and slightly hurt Wikipedia PPL.

### 6.7 A bug we hit (good for the "problems met" part of 2.3)
Some raw Python files use Windows line endings (`\r\n`). Python's text reader converts them silently, so the file the tools read
and the file our test read were different. The consistency test caught it. Fix: normalize line endings when loading (`normalize_newlines`).

---

## 7. How to run, and how to read the outputs

```
.venv/bin/python -m quantize.calib.build_calib                         # done once, ~10 s
.venv/bin/python -m quantize.run_matrix configs/quant/qwc14b.yaml --dry-run
.venv/bin/python -m quantize.run_matrix configs/quant/qwc14b.yaml --only gguf
```

Steps skip outputs that already exist, so a stopped run restarts with the same command.

| Output | Where |
|---|---|
| Models | `models/gguf/<size>/`, `models/exl2/<size>/`, `models/awq/<size>/` (symlinks to the NTFS store `/mnt/winssd/quantbench`) |
| Scratch | `work/gguf/<size>/` on ext4: BF16 GGUF and KLD reference logits; delete by hand when a model is finished |
| Integrity | `.venv/bin/python -m quantize.verify` re-hashes every file against the manifest |
| Names | `qwc14b-gguf-Q3_K_M-im-code_v1`: model, format, level, imatrix flag, calibration set (pitfall 9) |
| Tool logs | `logs/quantize/<name>.log` (full stdout, command, exit code) |
| Manifest | `models/manifest.jsonl`: one line per artifact with bytes, measured bpw, SHA256, tool version, exact command |

Sanity checks after each model (the evaluation step will automate these):
1. Measured bpw is close to the table above (Q4_K_M ~4.9 on 14B).
2. A smoke prompt ("write a Python function that reverses a string") gives valid code, not repetition.
3. PPL on `code_heldout.txt` is a little above BF16. A huge jump means a broken quant.
4. KL divergence to BF16 (`kld-base` saves the BF16 log-probs once; ~77.6 MB per 512-token chunk, so we use 50 chunks).

---

## 8. What can go wrong

| Problem | Sign | What to do |
|---|---|---|
| GPU OOM in imatrix / perplexity on BF16 | CUDA out of memory | `-ngl auto` with `--fit on` (default) should avoid it; else give `--ngl 16` |
| CPU RAM OOM in AWQ | process killed (`dmesg`/`journalctl -k`: `Out of memory: Killed process`) | `--cpu-mem-gib` caps the weights in RAM and offloads the rest to disk (`work/`): 14 for 14B, 8 for 7B |
| EXL2 silent failure | exit 0, no output | wrapper raises `FileNotFoundError`; read `logs/quantize/<name>.log` |
| 2-bit collapse | PPL explodes, Pass@1 near 0 | real result, not a bug, if FP16/Q8 look right; report it with examples |
| Repetition loops | output repeats until max tokens | typical at 2 to 3 bits; the failure taxonomy counts them |
| Chat template mistakes | FP16 far below the published 88.4 (7B HumanEval) | check prompts first (pitfall 5) |
| Disk full | write errors | the matrix needs ~290 GB in total; plan storage first |
| AWQ VRAM/speed look like BF16 | transformers prints "Decompressing model" | transformers 5.17 has no int4 kernel for compressed-tensors `pack-quantized`; it dequantizes at load or on the first forward. Accuracy is still valid. Measure AWQ VRAM/TTFT/TPS in vLLM (Marlin kernels) |
| EXL2 dynamic generator fails | `Paged attention required Flash Attention 2.5.7` | flash-attn is not installed in `.venv-exl2`; use `ExLlamaV2DynamicGenerator(..., paged=False)` (fine at batch size 1) |
| EXL2 14B OOM on the LM head | `CUDA out of memory. Tried to allocate 2.90 GiB` after all 48 layers | GPTQ on the 152064 x 5120 head keeps FP32 weights, an FP32 quant buffer and an FP32 error copy (2.9 GiB each) plus the FP16 head: ~12 GiB, more than our 11.57 GiB. ExLlamaV2 itself switches to RTN only for heads over 1e9 params; ours is 778M. Fix: `quantize/exl2_convert.py` sends the head down that RTN path (`head_rtn: true` in `qwc14b.yaml`); decoder layers keep GPTQ. Interrupted compiles resume from `work/` (`-res`) |
| AWQ 14B OOM in the calibration forward | `Sequential pipeline ran out of memory` | llm-compressor keeps cached layer inputs on the GPU for dense models; for 14B, `down_proj` inputs alone are 256 x 512 x 13824 BF16 = 3.6 GB. Fix: `AWQModifier(offload_device=cpu)` in large-model mode (`--cpu-mem-gib`). Same result, tensors only live elsewhere |
| RAM pressure in 14B AWQ | swap 100% used, available RAM fell to 1.25 GB while saving | process stayed at ~23 GB (14 GiB weights cap + activation cache); it finished, but close other apps during 14B AWQ |
| AWQ warns "24 mappings were skipped" | one per layer | the `v_proj -> o_proj` scale cannot be folded with GQA (v_proj outputs `n_kv_heads*head_dim`, o_proj takes `hidden_size`). Expected in every AWQ implementation |
| EXL2 output wrong at every bpw, even 8.0 | broken code (`re.sub(r[^a-zA-Z]', ...)`), PPL far from BF16 (7B 8.0 bpw: 4.49 vs 2.25 on code, but 5.49 vs 11.09 on wiki) | ExLlamaV2 0.3.2 SDPA path without flash-attn runs prefill with **no causal mask** (bug in `attn.py`, see section 11). Signature: error largest at the first token, near zero at the last. Fix: `quantize/exl2_patch.py`, imported by the converter launcher and every EXL2 runner; reconvert. Lesson: a quant that is equally bad at 8 and 2.5 bits points at the runtime, not the rounding |
| Plain Q3_K_M/Q2_K collapse on one model only (3B) | KLD 1.8 / 10.3, repetition or garbage, while Q4_K_M is fine | one fragile tensor (3B: `blk.1.ffn_gate`): rounding wakes silent SwiGLU neurons, which create fake attention sinks. Find it by `--tensor-type <class>=q8_0`, then by layer; keep that tensor at Q8_0 (section 12). An imatrix may or may not hide it |
| k-quant falls back to Q5_0/Q8_0 | `ncols ... not divisible by 256` | only for widths that are not multiples of 256 (0.5B: 896). Our 3B/7B/14B widths (2048/11008, 3584/18944, 5120/13824) are all multiples of 256 |

---

## 9. Smoke test on Qwen2.5-Coder-0.5B-Instruct (2026-10-25)

The whole pipeline ran once on the 0.5B model (`configs/quant/qwc0.5b.yaml`, not part of the study) to prove the scripts work.
Times: GGUF stage 1.6 min, EXL2 2.6 min, AWQ 2.5 min. Every output loaded and generated code.

KL divergence to BF16 on `code_heldout.txt` (10 chunks of 512, so only a first look):

| Model | Measured bpw | PPL | Mean KLD | Same top token |
|---|---|---|---|---|
| BF16 | 16.10 | 2.725 | 0 | 100% |
| Q8_0 | 8.60 | 2.726 | 0.00056 | 98.9% |
| Q4_K_M (no imatrix) | 6.44 | 2.760 | 0.01104 | 96.0% |
| Q4_K_M + code imatrix | 6.44 | 2.753 | **0.00701** | 97.2% |
| Q2_K | 5.48 | 2.848 | 0.04922 | 92.9% |

What it teaches:
- The ladder behaves as expected: KLD grows about 20x from Q8 to Q4 and 4x again to Q2.
- **Code imatrix cut Q4_K_M KLD by 37%** at the same file size. A first hint for RQ3b; the real test is on 7B/14B with Pass@1.
- The bpw values are high because 0.5B is tiny: hidden size 896 is not a multiple of 256, so most tensors fall back to Q5_0/Q8_0,
  and the tied 136M-parameter embedding (27% of all weights) is stored at Q8_0. This does not happen for 3B/7B/14B.
- (The 0.5B EXL2 models were made before the mask fix of section 11.5. Their sizes are valid, their outputs are not.)
- EXL2 "4.0 bpw" measured 9.13 bpw for the same reason: decoder 179 MB at 4 bits, but FP16 embedding 272 MB and 6-bit head 112 MB.
  For 14B the embedding share is ~5% (778M of 14.77B), so the gap is much smaller. Always compare by measured bpw.
- Q2_K already shows a typical low-bit failure. Asked for a palindrome check that ignores case and punctuation, it wrote valid code
  that is wrong: `return s.lower() == s[::-1]`. BF16, Q8_0 and Q4_K_M wrote a correct version. This is a "wrong output (logic)" case
  for the failure taxonomy.

---

## 10. Qwen2.5-Coder-14B-Instruct quantized (2026-10-25)

All nine 14B models of the matrix, plus imatrix, EXL2 measurement and BF16 KLD reference logits.
All 14 artifacts pass `quantize.verify` (110 GB re-hashed in 94 s).

| Model | Size | Measured bpw | Step time | Greedy palindrome code |
|---|---|---|---|---|
| GGUF Q4_K_M (plain / code imatrix) | 8.99 GB | 4.868 | ~1 / 2 min | correct / correct |
| GGUF Q3_K_M (plain / code imatrix) | 7.34 GB | 3.975 | ~1 min | correct / correct |
| GGUF Q2_K (plain / code imatrix) | 5.77 GB | 3.126 | ~1 / 2 min | correct / correct |
| EXL2 4.0 bpw, code_v1, RTN head | 8.78 GB | 4.756 | ~20 min | correct |
| EXL2 3.0 bpw, code_v1, RTN head | 7.13 GB | 3.861 | ~18 min | **syntax error**: `''.join(filter(str.isalnum, s).lower()` |
| AWQ w4g128, code_v1 | 9.98 GB | 5.406 | ~55 min | not runnable here (see below) |

Other times: BF16 convert 1.4 min, imatrix 21 min (512 chunks), EXL2 measurement 26 min, KLD logits 1.6 min per text.
Measured bpw is above the nominal bits because of the mixes (GGUF), the FP16 embedding and 6-bit head (EXL2),
and the BF16 embedding and LM head (AWQ: 1.56B of 14.77B weights stay 16-bit).

> **Correction (2026-10-27).** The EXL2 rows above were made with the ExLlamaV2 SDPA causal-mask bug (section 11), so their generations are not valid. The 14B EXL2 models were reconverted with the fix; the corrected numbers are in section 11.

### KL divergence to BF16 (50 chunks of 512, `llama-perplexity --kl-divergence`)

| GGUF | KLD code_heldout | KLD wiki_test | PPL wiki (BF16 = 7.465) |
|---|---|---|---|
| Q4_K_M | 0.00383 | 0.01370 | 7.546 |
| Q4_K_M + code imatrix | 0.00307 (-20%) | 0.01119 (-18%) | 7.574 |
| Q3_K_M | 0.01194 | 0.04689 | 7.887 |
| Q3_K_M + code imatrix | 0.00921 (-23%) | 0.03513 (-25%) | 7.783 |
| Q2_K | 0.05329 | 0.20224 | 9.018 |
| Q2_K + code imatrix | 0.03354 (-37%) | 0.13619 (-33%) | 8.685 |

What it means (first look, not the final analysis):
- The imatrix helps more as bits drop: -20% KLD at Q4, -37% at Q2. This matches the project's hypothesis.
- It also helps on Wikipedia. So this shows "imatrix vs no imatrix"; whether *code* calibration beats *general*
  calibration needs the `wiki_v1` imatrix, which is in the 7B ablation.
- At Q4_K_M the imatrix version has lower KLD but slightly higher wiki PPL (7.574 vs 7.546). PPL averages
  the log-probability of one token; KLD compares the whole distribution. Report KLD as the main closeness metric.
- KLD on wiki is 3 to 4x higher than on code: the code-tuned model is most "sure" on code, so rounding moves it less there.

### Deviations and limits found on 14B
1. **EXL2 LM head by RTN.** GPTQ on the 778M-parameter head needs ~12 GiB of VRAM (FP32 weights, quant buffer,
   error copy, FP16 head), more than our 11.57 GiB. `quantize/exl2_convert.py` uses ExLlamaV2's own RTN path for the
   head (the tool does this by itself for heads over 1e9 params). Decoder layers keep GPTQ. 3B/7B heads fit and keep GPTQ.
2. **AWQ cache on CPU.** `AWQModifier(offload_device=cpu)` for 14B; the activation cache (~6 GB per layer) does not fit
   next to the layer in VRAM. Process RSS peaked at ~23 GB; swap was full while saving. Close other apps for this step.
3. **AWQ 14B cannot be run with transformers on this laptop.** transformers dequantizes compressed-tensors int4 to BF16
   (29.5 GB), and accelerate disk offload fails together with compressed-tensors. A layer-level CPU check
   (`scripts/sanity/check_awq_layers.py`) shows the checkpoint is sound: relative error of the layer update vs BF16 is
   0.078 / 0.151 / 0.074 at layers 0 / 24 / 47, which is 2% / 5% / 21% lower than plain RTN int4 g128.
   Running it needs vLLM (int4 Marlin kernels), and even there 9.98 GB of weights on an 11.57 GB GPU leaves little for
   the KV cache. This is itself a finding for RQ2/RQ4: at 14B, AWQ's 16-bit embedding and head cost ~3.1 GB.

## 11. Qwen2.5-Coder-7B-Instruct quantized, and the EXL2 fix (2026-10-27)

All 7B models of the matrix (7 GGUF levels, 4 imatrix variants, 7 EXL2, 2 AWQ) plus the reconverted 14B EXL2 models.
`quantize.verify` passes for all of them (7B: 26 artifacts, 14B: 14). Logs: `logs/run_7b.log`, `logs/run_7b_awq.log`,
`logs/run_exl2_fix.log`, `logs/sanity_7b_gguf.log`, `logs/sanity_exl2_fixed.log`, `logs/sanity_7b_awq_*.log`.

### 11.1 GGUF ladder (KLD to BF16, 50 chunks of 512)

BF16 reference: PPL code 2.1849, wiki 9.1679. Every level wrote correct palindrome code.

| GGUF | Size | Measured bpw | KLD code | KLD wiki | Same top token code / wiki | PPL code | PPL wiki |
|---|---|---|---|---|---|---|---|
| Q8_0 | 8.10 GB | 8.507 | 0.000143 | 0.000500 | 99.56 / 98.78% | 2.1854 | 9.174 |
| Q6_K | 6.25 GB | 6.570 | 0.000548 | 0.001884 | 99.18 / 97.69% | 2.1857 | 9.200 |
| Q5_K_M | 5.44 GB | 5.720 | 0.001719 | 0.005599 | 98.59 / 96.10% | 2.1902 | 9.197 |
| Q4_K_M | 4.68 GB | 4.919 | 0.005409 | 0.017114 | 97.52 / 93.62% | 2.1833 | 9.275 |
| Q3_K_M | 3.81 GB | 4.001 | 0.016429 | 0.057425 | 95.92 / 88.31% | 2.2136 | 9.669 |
| Q3_K_M + code imatrix | 3.81 GB | 4.001 | 0.012468 | 0.043373 | | 2.1925 | 9.487 |
| Q3_K_M + wiki imatrix | 3.81 GB | 4.001 | 0.012601 | 0.042217 | | 2.1981 | 9.484 |
| Q2_K | 3.02 GB | 3.168 | 0.072539 | 0.243780 | 91.49 / 76.89% | 2.2575 | 11.253 |
| Q2_K + code imatrix | 3.02 GB | 3.168 | 0.043757 | 0.149484 | | 2.2362 | 10.455 |
| Q2_K + wiki imatrix | 3.02 GB | 3.168 | 0.045247 | 0.142149 | | 2.2377 | 10.459 |

BF16 GGUF: 15.24 GB, 16.007 bpw.

### 11.2 The calibration ablation (RQ3), first answer

Two separate questions, and the data separates them:
- **imatrix or not:** a large effect. At Q3_K_M KLD drops about 24%, at Q2_K about 38 to 42%, on both texts.
  This is the same pattern as 14B (section 10).
- **Code or general calibration text:** a small effect. Each imatrix is 1 to 5% better on its own domain
  (code imatrix: Q2_K code KLD 0.0438 vs 0.0452; wiki imatrix: Q2_K wiki KLD 0.1421 vs 0.1495).
  So for GGUF, "use an imatrix" matters much more than "which text". Pass@1 has to confirm this.

EXL2 tells a different story (11.4): there the calibration domain matters a lot at low bpw.

### 11.3 AWQ (llm-compressor, W4A16_ASYM, group 128)

| Model | Size | Measured bpw | Layer error AWQ / RTN (layers 0, 14, 27) | Palindrome code |
|---|---|---|---|---|
| AWQ code_v1 | 5.57 GB | 5.852 | 0.0792 / 0.0807, 0.1531 / 0.1576, 0.0972 / 0.1192 | correct |
| AWQ wiki_v1 | 5.57 GB | 5.852 | 0.0821, 0.1542, 0.0983 | correct |

- Quantization: about 28 min per model, peak VRAM 6.8 GiB, process RAM about 24 GB with `cpu_mem_gib: 8`
  (without it the run was OOM-killed at layer 26/28).
- The layer check (`scripts/sanity/check_awq_layers.py 7b <calib>`) compares the layer output with BF16 on CPU.
  AWQ beats plain RTN int4 g128 in every checked layer, most in the last layer (-18%). Code calibration is slightly
  better than wiki calibration on this check.
- Measured bpw 5.85 is far above 4: the BF16 embedding and LM head are 1.09B of the 7.62B weights.
  At the same file size GGUF gives Q5_K_M. This matters for RQ3 (equal bit budget).
- Generation ran in transformers, which dequantizes to BF16 (about 15 GB), so the whole model ran on the CPU
  (`AWQ_GPU_MEM=2GiB`, about 50 s for 80 tokens). Fine for a sanity check, useless for speed. Speed needs vLLM.

### 11.4 EXL2 after the mask fix (7B and 14B)

PPL with `scripts/sanity/ppl_exl2.py` (the llama-perplexity procedure: 50 chunks of 512, second half scored).
The 8.0 bpw row matches BF16, which shows the two procedures are comparable.

| Model | Target bpw | Measured bpw | Calib PPL (converter) | PPL code | PPL wiki | Palindrome code |
|---|---|---|---|---|---|---|
| 7B BF16 (llama.cpp) | | 16.007 | | 2.1849 | 9.168 | correct |
| 7B code_v1 | 8.0 | 8.426 | 2.2403 | 2.1895 | 9.178 | correct |
| 7B code_v1 | 6.0 | 6.744 | 2.2404 | 2.1887 | 9.211 | correct |
| 7B code_v1 | 4.0 | 5.030 | 2.2547 | 2.2054 | 9.536 | correct |
| 7B code_v1 | 3.0 | 4.173 | 2.3209 | 2.2546 | 11.293 | correct |
| 7B wiki_v1 | 3.0 | 4.173 | 11.2623 | 2.2369 | 9.842 | correct |
| 7B code_v1 | 2.5 | 3.745 | 2.3699 | 2.2909 | 12.915 | correct |
| 7B wiki_v1 | 2.5 | 3.745 | 12.3325 | 2.3838 | 11.029 | correct |
| 14B BF16 (llama.cpp) | | | | 2.1807 | 7.465 | |
| 14B code_v1, RTN head | 4.0 | 4.756 | 2.1791 | 2.1975 | 7.822 | correct |
| 14B code_v1, RTN head | 3.0 | 3.861 | 2.2262 | 2.2456 | 9.124 | correct |

Sizes are unchanged from the bugged run (the bit allocation only shifted): 7B 8.02 / 6.42 / 4.79 / 3.97 / 3.56 GB,
14B 8.78 / 7.13 GB. The calibration PPL is measured by the converter on its own calibration text, so the
wiki_v1 rows show wiki PPL there.

What it means (first look):
- **EXL2 overfits its calibration domain at low bpw.** With code calibration, 7B 3.0 bpw keeps code PPL close to BF16
  (+3%) but wiki PPL rises 23%. Wiki calibration cuts that to +7%. GGUF imatrix variants differ by only 1 to 5%.
  EXL2 uses the calibration data twice (to choose the bit allocation per layer and inside GPTQ), so it leans on it harder.
- At 3.0 bpw, wiki calibration even gave slightly lower code PPL (2.237 vs 2.255). At 2.5 bpw code calibration wins
  on code (2.291 vs 2.384). 12,800 scored tokens is a small sample; Pass@1 decides.
- At similar measured bpw, GGUF is closer to BF16 than EXL2 on these texts. Q4_K_M (4.92 bpw) has code 2.183, wiki 9.275;
  EXL2 4.0 (5.03 bpw) has 2.205 and 9.536. Q3_K_M + code imatrix (4.00 bpw) has 2.193 and 9.487; EXL2 3.0 (4.17 bpw)
  has 2.255 and 11.29. Part of EXL2's measured bpw goes to the FP16 embedding, which does not help prediction.
- The 14B 3.0 bpw syntax error in section 10 was the mask bug, not the low bit width.

### 11.5 The mask bug (good material for report 2.3, "problems met")

How it showed up: after the first 7B EXL2 run, every level wrote slightly broken code, even 8.0 bpw
(`re.sub('[[^ alphanumeric]]', '', s)` at 2.5 bpw). An 8-bit model should be almost lossless (GGUF Q8_0: KLD 0.00014),
so the rounding could not be the cause.

How it was found, step by step:
1. PPL at 8.0 bpw: 4.49 on code (BF16 2.25) but 5.49 on wiki (BF16 11.09). Better than BF16 on wiki is impossible
   for a causal model unless it sees the future. Old calibration PPL in the compile logs was about 6.6 at every bpw.
2. FP16 overflow ruled out. Qwen2.5-7B has a massive activation on token 0 (dim 2570, about 3900 by layer 13), but
   plain torch FP16 layers matched BF16 at about 1%.
3. Per-module comparison with a manual reference: the MLP matched at 0.4%, attention did not. The error was largest
   at the first token (0.83) and near zero at the last (0.01). That is the signature of a missing causal mask:
   the last token is allowed to see everything anyway.
4. Cause in `exllamav2/attn.py`, `_attn_torch`: `if layer_idx in block_diag_layers or causal:` sends every prefill
   to the block-diagonal mask, which is `None` without packed sequences, so SDPA gets no mask. This path is only used
   without flash-attn and xformers, which is our setup. ExLlamaV2 is archived, so we patch it at import time
   (`quantize/exl2_patch.py`) and fail loudly if the line ever changes.
5. The converter itself runs the same forward passes, so the models had to be rebuilt, not only the runner fixed.
   After reconversion, calibration PPL fell from 6.6 to 2.24 (7B 8.0 bpw) and from 2.76 to 2.18 (14B 4.0 bpw).

Lessons for the method section:
- Check every runtime at its highest bit width against BF16 PPL before trusting any lower level.
  "It writes plausible code" is not a check.
- A quant that is equally bad at 8 and 2.5 bits points at the runtime, not at the rounding.
- An impossible number (PPL below BF16) is the most useful clue.
- The bugged models are kept in `models/exl2/_nomask_bug/` only until deleted; no numbers come from them.

---

## 12. Qwen2.5-Coder-3B-Instruct quantized, and the layer-1 gate collapse (2026-10-27)

The 3B model gives the clean speed curve (it fits on the GPU at 16 bits). All 23 artifacts pass `quantize.verify`.
Logs: `logs/run_3b.log`, `logs/run_3b_imatrix.log`, `logs/sanity_3b_*.log`. The whole matrix took about 1 hour.
3B ties its embedding and LM head (one 311M-parameter matrix, 10% of the 3.09B weights).

### 12.1 GGUF ladder (KLD to BF16, 50 chunks of 512)

BF16 reference (6.18 GB, 16.017 bpw): PPL code 2.2496, wiki 9.851.

| GGUF | Size | Measured bpw | KLD code | KLD wiki | Same top token (code) | PPL code | PPL wiki | Palindrome code |
|---|---|---|---|---|---|---|---|---|
| Q8_0 | 3.29 GB | 8.517 | 0.000326 | 0.001051 | 99.34% | 2.2520 | 9.892 | correct |
| Q6_K | 2.54 GB | 6.580 | 0.001209 | 0.003773 | 98.91% | 2.2491 | 9.945 | correct |
| Q5_K_M | 2.22 GB | 5.768 | 0.004010 | 0.011630 | 98.02% | 2.2468 | 9.970 | correct |
| Q4_K_M | 1.93 GB | 5.003 | 0.011262 | 0.039530 | 96.78% | 2.2587 | 10.327 | correct |
| **Q3_K_M** | 1.59 GB | 4.123 | **1.809** | **1.814** | 61.57% | 12.07 | 53.95 | broken (repeats the signature) |
| Q3_K_M + code imatrix | 1.59 GB | 4.123 | 0.3809 | 0.6283 | 85.55% | 3.129 | 17.46 | **syntax error**: `cleaned_string[::-1::-1]` |
| Q3_K_M-g1q8 | 1.60 GB | 4.160 | 0.03369 | 0.1032 | 94.04% | 2.2925 | 10.781 | correct |
| Q3_K_M-g1q8 + code imatrix | 1.60 GB | 4.160 | 0.02279 | 0.0786 | 95.49% | 2.2813 | 10.674 | correct |
| **Q2_K** | 1.27 GB | 3.305 | **10.31** | **9.470** | 0.83% | 52,746 | 79,091 | garbage (`program program ...`) |
| Q2_K + code imatrix | 1.27 GB | 3.305 | 0.07831 | 0.2254 | 90.71% | 2.3431 | 12.320 | correct |
| Q2_K-g1q8 | 1.29 GB | 3.348 | 0.1742 | 0.5908 | 86.98% | 2.5226 | 17.042 | correct |
| Q2_K-g1q8 + code imatrix | 1.29 GB | 3.348 | 0.07833 | 0.2241 | 90.73% | 2.3428 | 12.271 | correct |

`g1q8` = the standard mix plus `--tensor-type 'blk\.1\.ffn_gate=q8_0'`: one tensor (22.5M weights) kept at 8 bits, +14 MB.
Plain Q3_K_M and Q2_K of 7B and 14B do not show this (7B Q2_K KLD 0.073, section 11).

### 12.2 How the cause was found

1. **Not the kernels.** Q3_K_M gives the same PPL on GPU and CPU (`-ngl 99` vs `-ngl 0`: 10.2052 both, 5 chunks).
2. **Not the tied head.** `gguf_dump.py` shows `token_embd` at Q6_K in every mix; llama.cpp gives the tied matrix the output type.
3. **One tensor class.** Q3_K_M with one class at Q8_0 (`--tensor-type <class>=q8_0`), PPL on 5 chunks:
   attn_q 10.08, attn_k 10.33, attn_v 10.46, attn_output 10.79, ffn_up 8.56, ffn_down 10.32, **ffn_gate 2.25** (BF16 2.20).
4. **One layer.** Bisection over layers: only `blk.1.ffn_gate` at Q8_0 gives 2.26; any other single layer stays at 10 to 14.
5. **Mechanism** (`transformers`, BF16 on CPU, one 512-token window of `code_heldout`; only the layer-1 gate swapped for the
   dequantized GGUF tensor):

   | Layer-1 gate | PPL | Tokens with \|residual\| > 200 after layer 2 | Largest layer-1 MLP neuron (over tokens) |
   |---|---|---|---|
   | BF16 | 3.08 | 1 (token 0) | 13.4 |
   | from Q4_K_M | 3.08 | 1 (token 0) | 13.6 |
   | from Q3_K_M | 23.5 | 55 | 63.7 (neuron 7699) |
   | from Q2_K | 81,744 | 336 | 1558 (neuron 10375) |

   Qwen2.5-3B builds its attention sink on token 0 in layer 2 (residual dim 318 grows from 34 to 1360).
   In SwiGLU, $h = \mathrm{SiLU}(W_g x) \odot (W_u x)$, and $\mathrm{SiLU}(z) \approx 0$ for $z \ll 0$. Layer-1 neurons
   that are silent in BF16 (gate pre-activation negative) become active after rounding, and layer 2 then turns those tokens
   into extra massive activations. Attention now has many fake sinks and the model falls apart.
   The layer-1 gate also has the heaviest outliers of the layers checked (max 46 standard deviations, 22 rows above 20 std;
   other layers 16 to 27 std), so 2 and 3-bit groups there are coarse.

### 12.3 What it means for the study

- **A cliff, not a slope.** For 3B, plain Q4_K_M is fine (KLD 0.011) and plain Q3_K_M is unusable. "Lower bits lose a bit
  more" (hypothesis 3.3) does not hold for small models: one tensor can break the whole model.
- **Qwen's own release avoids it** by AWQ scaling before rounding (12.5).
- **The imatrix is not a reliable fix.** It rescued Q2_K (KLD 10.3 to 0.078) but not Q3_K_M (1.81 to 0.38, syntax errors).
  Whether rounding flips the silent neurons is partly luck.
- **The targeted fix works at every level.** Keeping the one tensor at 8 bits costs 0.9% of the file and brings Q3_K_M to
  KLD 0.023 to 0.034, close to the 7B ladder. This is a cheap form of mixed precision, the idea behind the `_M` mixes
  and EXL2's measurement.
- **EXL2 and AWQ do not collapse** (12.4). GPTQ compensates rounding error using the real activations, and EXL2's
  measurement gives sensitive layers more bits. This is a point for RQ3 at small model size.
- **For the benchmark:** evaluate the plain Q3_K_M and Q2_K too. They are what default `llama-quantize` produces, and they
  are clean examples for the failure taxonomy (repetition, garbage, syntax errors). Report the g1q8 variants as our fix,
  with the exact flag. State that Q2_K + imatrix and Q2_K-g1q8 + imatrix are almost identical (KLD 0.07831 vs 0.07833).

### 12.4 EXL2 and AWQ (3B)

| Model | Size | Measured bpw | Calib PPL (converter) | PPL code | PPL wiki | Palindrome code |
|---|---|---|---|---|---|---|
| EXL2 8.0, code_v1 | 3.64 GB | 9.440 | 2.3166 | 2.2543 | 9.864 | correct |
| EXL2 6.0, code_v1 | 2.95 GB | 7.654 | 2.3179 | 2.2553 | 9.889 | correct |
| EXL2 4.0, code_v1 | 2.26 GB | 5.857 | 2.3367 | 2.2682 | 10.369 | correct |
| EXL2 3.0, code_v1 | 1.91 GB | 4.958 | 2.4585 | 2.3579 | 13.166 | correct (adds an example call) |
| EXL2 2.5, code_v1 | 1.74 GB | 4.508 | 2.5639 | 2.4053 | 16.066 | correct |
| AWQ w4g128, code_v1 | 2.06 GB | 5.352 | | | | correct |

- EXL2 bpw is high on 3B because the tied matrix is stored twice: FP16 embedding plus a separate 6-bit head
  (311M weights each, against 3.09B counted once). Compare EXL2 and GGUF by measured bpw, never by target.
- As on 7B, code calibration keeps code PPL close (+7% at 2.5 bpw) while wiki PPL rises 63%.
- AWQ layer check (relative error AWQ / RTN, layers 0 / 18 / 35): 0.0980 / 0.0993, 0.1577 / 0.1691, 0.0926 / 0.1132.
  3B AWQ runs on the GPU in transformers (dequantized, peak 6110 MiB), unlike 7B and 14B.

### 12.5 Comparison with Qwen's official GGUF release

`Qwen/Qwen2.5-Coder-3B-Instruct-GGUF` @ `f74adce` (Nov 2024), files `q3_k_m` and `q2_k`, SHA256 matched to the Hub,
stored in `quantbench/gguf/3b/official/` (outside our manifest; hashes in `official.sha256`). Same KLD reference
(our BF16 logits, 50 chunks of 512), same prompt. Log: `logs/sanity_3b_official.log`.

| Model | Size | Measured bpw | KLD code | KLD wiki | Same top token (code) | PPL code | PPL wiki | Palindrome code |
|---|---|---|---|---|---|---|---|---|
| ours Q3_K_M (plain) | 1.59 GB | 4.123 | 1.809 | 1.814 | 61.57% | 12.07 | 53.95 | broken |
| ours Q3_K_M-g1q8 + code imatrix | 1.60 GB | 4.160 | 0.02279 | 0.0786 | 95.49% | 2.2813 | 10.674 | correct |
| official q3_k_m | 1.72 GB | 4.470 | 0.02588 | 0.0929 | 94.79% | 2.2907 | 11.034 | correct |
| ours Q2_K (plain) | 1.27 GB | 3.305 | 10.31 | 9.470 | 0.83% | 52,746 | 79,091 | garbage |
| ours Q2_K + code imatrix | 1.27 GB | 3.305 | 0.07831 | 0.2254 | 90.71% | 2.3431 | 12.320 | correct |
| official q2_k | 1.38 GB | 3.569 | 0.09720 | 0.2981 | 89.98% | 2.3862 | 12.827 | correct |

How the official files were made:
- The GGUF metadata says `general.name = 'Qwen2.5 Coder 3B Instruct AWQ'`, `general.finetune = 'Instruct-AWQ'`, and has no
  imatrix keys. Qwen's llama.cpp guide (qwen.readthedocs.io, "Quantization > llama.cpp") describes exactly this: run AutoAWQ
  with `export_compatible=True`, which only rescales the weights and does not quantize them, convert that model to GGUF,
  then run plain `llama-quantize`. The guide says this gives similar quality at lower bpw.
- The decoder tensor mix is **identical** to ours (checked tensor by tensor with `GGUFReader`), including `blk.1.ffn_gate` at
  Q3_K / Q2_K. The only other difference: an older converter wrote the tied matrix twice, `token_embd` at Q3_K / Q2_K plus
  a separate `output.weight` at Q6_K. That is why the files are larger: +0.35 bpw (Q3_K_M) and +0.26 bpw (Q2_K), which is the extra 311M-weight copy.

Why the official files do not collapse:
- AWQ scales the input channels of each linear layer by $s$ and divides the previous norm by $s$ (exact in FP). Reading
  $s$ back from the layer-1 `ffn_norm` of the official file gives scales from 0.016 to 61 (median 0.77).
- Mapped back to the original space ($W_g^{\text{official}} / s$) and swapped into the BF16 model like in 12.2, the official
  layer-1 gate gives PPL **3.078** (BF16 3.078) and only token 0 as a sink, at both Q3_K and Q2_K.
- Yet its weight error is larger than ours: relative error 0.25 (Q3_K) and 0.96 (Q2_K). AWQ moves the rounding error into
  channels with tiny activations, where it does not reach the output. This is the AWQ objective in one number:
  the output error $\|Q(W s)(s^{-1}X) - WX\|$ matters, not the weight error $\|Q(W) - W\|$.

What it means:
- The collapse is a property of **plain** k-quant rounding on 3B, not of the k-quant mix. Three fixes work: AWQ scaling
  before rounding (Qwen's recipe), an imatrix (Q2_K only, by luck), and the one-tensor override (every level).
- At about the same size our best variants match or beat the official files (Q3_K_M: KLD 0.023 vs 0.026 at 0.31 fewer bpw;
  Q2_K + imatrix: 0.078 vs 0.097 at 0.26 fewer bpw).
- For report 3.3 (literature benchmark): the official GGUF numbers are a fair external reference for 3B at 3 and 2 bits.
  Possible extra variant (not built): our own AWQ-scaled BF16 -> GGUF, to test Qwen's recipe on 7B. llm-compressor has no
  `export_compatible` mode, so this would need old AutoAWQ in a separate venv.

---

## Glossary
- **bpw**: bits per weight, measured from file size.
- **Calibration**: running sample text through the FP model to collect activation statistics. No training, no gradient updates.
- **GQA**: grouped query attention; several query heads share one KV head (Qwen2.5-14B: 40 query, 8 KV).
- **imatrix**: per-column mean squared activation, used to weight rounding error in GGUF.
- **KLD**: KL divergence between BF16 and quantized next-token distributions; more sensitive than PPL.
- **Salient channel**: an input channel with large activations; errors there hurt the output most.
- **W4A16**: 4-bit weights, 16-bit activations.
