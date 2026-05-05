from __future__ import annotations

import gc

import torch
from transformers import AutoTokenizer, AutoModelForCausalLM

from .config import DEFAULT_TELE_LLM, GENERATION_MAX_SECONDS, MAX_NEW_TOKENS


class TeleLLMManager:
    def __init__(self, default_model: str = DEFAULT_TELE_LLM):
        self.default_model = default_model
        self.loaded: dict[str, dict] = {}
        self.active_model_name: str | None = None

    def load(self, model_name: str = DEFAULT_TELE_LLM) -> None:
        if model_name in self.loaded:
            self.active_model_name = model_name
            return

        if not torch.cuda.is_available():
            print("[WARN] CUDA not available. Model will run on CPU and will be slow.")

        dtype = torch.float16 if torch.cuda.is_available() else torch.float32
        tokenizer = AutoTokenizer.from_pretrained(model_name, use_fast=True)
        model = AutoModelForCausalLM.from_pretrained(
            model_name,
            dtype=dtype,
            device_map="auto" if torch.cuda.is_available() else None,
            low_cpu_mem_usage=True,
        )
        if not torch.cuda.is_available():
            model = model.to("cpu")

        # Correct order: pad token guard after model load, so resize works if needed.
        if tokenizer.pad_token is None:
            if tokenizer.eos_token is not None:
                tokenizer.pad_token = tokenizer.eos_token
            else:
                tokenizer.add_special_tokens({"pad_token": "[PAD]"})
                model.resize_token_embeddings(len(tokenizer))

        model.eval()
        self.loaded[model_name] = {"tokenizer": tokenizer, "model": model}
        self.active_model_name = model_name

    def unload(self, model_name: str | None = None) -> None:
        target = model_name or self.active_model_name
        if target and target in self.loaded:
            del self.loaded[target]
        self.active_model_name = next(iter(self.loaded), None) if self.loaded else None
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
            torch.cuda.ipc_collect()

    def generate(self, prompt: str, model_name: str | None = None, max_new_tokens: int = MAX_NEW_TOKENS) -> str:
        model_name = model_name or self.default_model
        self.load(model_name)
        bundle = self.loaded[model_name]
        tokenizer = bundle["tokenizer"]
        model = bundle["model"]

        inputs = tokenizer(
            prompt,
            return_tensors="pt",
            truncation=True,
            max_length=8192,
        ).to(model.device)

        with torch.no_grad():
            output = model.generate(
                **inputs,
                max_new_tokens=max_new_tokens,
                max_time=GENERATION_MAX_SECONDS,
                do_sample=False,
                repetition_penalty=1.08,
                pad_token_id=tokenizer.pad_token_id,
                eos_token_id=tokenizer.eos_token_id,
            )
        generated = output[0, inputs["input_ids"].shape[-1]:]
        return tokenizer.decode(generated, skip_special_tokens=True).strip()
