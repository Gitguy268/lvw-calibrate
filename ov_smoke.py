#!/usr/bin/env python3
"""Greedy 16-token generation with an exported OpenVINO model on CPU. usage: ov_smoke.py DIR"""
import sys

from optimum.intel import OVModelForCausalLM
from transformers import AutoTokenizer

path = sys.argv[1]
tok = AutoTokenizer.from_pretrained(path)
model = OVModelForCausalLM.from_pretrained(path, device="CPU")
ids = tok("The capital of France is", return_tensors="pt")
out = model.generate(**ids, max_new_tokens=16, do_sample=False)
print(repr(tok.decode(out[0], skip_special_tokens=True)))
