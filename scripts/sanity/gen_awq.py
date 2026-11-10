import os, sys, time, torch
from transformers import AutoModelForCausalLM, AutoTokenizer
# AWQ_GPU_MEM: device_map budget, counted in packed int4 bytes; weights are then dequantized to BF16 (~4x).
# 7B: 5GiB OOMs after dequantization; 2GiB puts every layer on the CPU (correct but ~50 s for 80 tokens).
tok = AutoTokenizer.from_pretrained(sys.argv[1])
model = AutoModelForCausalLM.from_pretrained(sys.argv[1], dtype="auto", device_map="auto", max_memory={0: os.environ.get("AWQ_GPU_MEM", "5GiB"), "cpu": "15GiB"}, offload_folder=sys.argv[2] if len(sys.argv) > 2 else None)
print("linear type:", type(model.model.layers[0].self_attn.q_proj).__name__, {k: str(v.dtype) for k, v in list(model.model.layers[0].self_attn.q_proj.state_dict().items())[:4]})
msgs = [{"role": "user", "content": "Write a Python function is_palindrome(s) that ignores case and non-alphanumeric characters. Only output code."}]
ids = tok.apply_chat_template(msgs, add_generation_prompt=True, return_tensors="pt", return_dict=True).to("cuda")
t = time.time()
out = model.generate(**ids, max_new_tokens=80, do_sample=False)
print(tok.decode(out[0, ids["input_ids"].shape[1]:], skip_special_tokens=True)); print(f"[{time.time()-t:.2f}s] peak {torch.cuda.max_memory_allocated()/2**20:.0f} MiB")
