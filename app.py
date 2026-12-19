#!/usr/bin/env python3
"""
Sardhan AI Factory — Mobile-friendly Gradio browser interface.
Compatible with Hugging Face Free CPU Spaces or optional ZeroGPU Spaces.
"""

from __future__ import annotations

import os

import gradio as gr
import torch
from peft import PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer

BASE_MODEL = os.environ.get("SARDHAN_BASE_MODEL", "Qwen/Qwen2.5-Coder-0.5B-Instruct")
ADAPTER_PATH = os.environ.get("SARDHAN_ADAPTER_PATH", "").strip()
SYSTEM_PROMPT = (
    "You are Sardhan AI, an accurate Python coding assistant. "
    "Return clean, runnable Python code inside a single ```python code block "
    "with no extra explanation unless asked."
)

try:
    import spaces  # type: ignore

    gpu_decorator = spaces.GPU
except Exception:
    def gpu_decorator(fn):
        return fn

tokenizer = None
model = None


def load_model():
    global tokenizer, model
    if model is not None:
        return model, tokenizer
    tokenizer = AutoTokenizer.from_pretrained(BASE_MODEL, trust_remote_code=False)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    dtype = torch.float16 if torch.cuda.is_available() else torch.float32
    loaded = AutoModelForCausalLM.from_pretrained(
        BASE_MODEL,
        torch_dtype=dtype,
        device_map="auto" if torch.cuda.is_available() else None,
        trust_remote_code=False,
    )
    if ADAPTER_PATH:
        loaded = PeftModel.from_pretrained(loaded, ADAPTER_PATH)
    loaded.eval()
    model = loaded
    return model, tokenizer


@gpu_decorator
def generate_reply(message: str, history: list[tuple[str, str]], max_tokens: int, temperature: float):
    mdl, tok = load_model()
    messages = [{"role": "system", "content": SYSTEM_PROMPT}]
    for user_msg, bot_msg in history or []:
        messages.append({"role": "user", "content": user_msg})
        if bot_msg:
            messages.append({"role": "assistant", "content": bot_msg})
    messages.append({"role": "user", "content": message})

    prompt = tok.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    inputs = tok(prompt, return_tensors="pt").to(mdl.device)
    with torch.no_grad():
        outputs = mdl.generate(
            **inputs,
            max_new_tokens=int(max_tokens),
            do_sample=temperature > 0,
            temperature=max(temperature, 1e-5),
            pad_token_id=tok.pad_token_id,
            eos_token_id=tok.eos_token_id,
        )
    gen = outputs[0][inputs["input_ids"].shape[1]:]
    return tok.decode(gen, skip_special_tokens=True)


demo = gr.ChatInterface(
    fn=generate_reply,
    title="Sardhan AI — Coding Assistant",
    description=f"Base model: {BASE_MODEL} · Adapter: {ADAPTER_PATH or 'none (base only)'}",
    additional_inputs=[
        gr.Slider(64, 1024, value=384, step=32, label="Max new tokens"),
        gr.Slider(0.0, 1.0, value=0.0, step=0.1, label="Temperature (0 = deterministic)"),
    ],
)

if __name__ == "__main__":
    demo.launch()
