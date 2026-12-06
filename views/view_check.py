"""Max logit difference between the original (trust_remote_code) model and a converted view. usage: view_check.py HF VIEW"""
import sys

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

tok = AutoTokenizer.from_pretrained(sys.argv[1], trust_remote_code=True)
ids = tok("The capital of France is Paris. The capital of Germany is Berlin. The largest planet in the solar system is", return_tensors="pt").input_ids
out = []
for path, trc in ((sys.argv[1], True), (sys.argv[2], False)):
    m = AutoModelForCausalLM.from_pretrained(path, dtype=torch.float32, trust_remote_code=trc).eval()
    with torch.no_grad():
        out.append(m(ids).logits[0])
    del m
d = (out[0] - out[1]).abs().max().item()
agree = (out[0].argmax(-1) == out[1].argmax(-1)).float().mean().item()
print(f"view check: max logit diff {d:.5f}, top-1 agreement {agree:.3f}")
sys.exit(0 if d < 1e-2 else 1)
