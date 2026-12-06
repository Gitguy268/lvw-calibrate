#!/usr/bin/env python3
"""Greedy 24-token answer from an exported OpenVINO model on CPU. usage: ov_smoke.py DIR
Uses the chat template when the tokenizer has one, so chat models get a fair prompt."""
import sys

from optimum.intel import OVModelForCausalLM
from transformers import AutoTokenizer

path = sys.argv[1]
tok = AutoTokenizer.from_pretrained(path)
model = OVModelForCausalLM.from_pretrained(path, device="CPU")
if tok.chat_template:
    text = tok.apply_chat_template([{"role": "user", "content": "What is the capital of France? Answer in one sentence."}],
                                   tokenize=False, add_generation_prompt=True)
else:
    text = "The capital of France is"
ids = tok(text, return_tensors="pt", add_special_tokens=not tok.chat_template)
out = model.generate(**ids, max_new_tokens=24, do_sample=False)
print(repr(tok.decode(out[0][ids["input_ids"].shape[1]:], skip_special_tokens=True)))
