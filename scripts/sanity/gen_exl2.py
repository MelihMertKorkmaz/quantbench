import os, sys, time
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))
import quantize.exl2_patch  # noqa: F401  causal mask fix for the SDPA path (no flash-attn here)
from exllamav2 import ExLlamaV2, ExLlamaV2Config, ExLlamaV2Cache, ExLlamaV2Tokenizer
from exllamav2.generator import ExLlamaV2DynamicGenerator, ExLlamaV2Sampler
cfg = ExLlamaV2Config(sys.argv[1]); cfg.max_seq_len = 1024
model = ExLlamaV2(cfg); cache = ExLlamaV2Cache(model, max_seq_len=1024, lazy=True); model.load_autosplit(cache)
tok = ExLlamaV2Tokenizer(cfg)
gen = ExLlamaV2DynamicGenerator(model=model, cache=cache, tokenizer=tok, paged=False)
p = "<|im_start|>user\nWrite a Python function is_palindrome(s) that ignores case and non-alphanumeric characters. Only output code.<|im_end|>\n<|im_start|>assistant\n"
s = ExLlamaV2Sampler.Settings.greedy()
t = time.time()
out = gen.generate(prompt=p, max_new_tokens=120, gen_settings=s, encode_special_tokens=True, stop_conditions=[tok.single_id("<|im_end|>")], completion_only=True)
print(out); print(f"[{time.time()-t:.2f}s]")
