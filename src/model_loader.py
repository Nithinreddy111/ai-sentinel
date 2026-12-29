"""
AI Sentinel - Language Model Loader

Loads and executes publicly available language models
without paid inference APIs.
"""

from time import perf_counter


MODELS = {
    "flan-t5": "google/flan-t5-base",
    "qwen": "Qwen/Qwen2.5-0.5B-Instruct"
}


class LanguageModel:

    def __init__(self, model_key):

        import torch

        from transformers import (
            AutoTokenizer,
            AutoModelForSeq2SeqLM,
            AutoModelForCausalLM
        )

        if model_key not in MODELS:
            raise ValueError(
                f"Unknown model: {model_key}"
            )

        self.torch = torch
        self.model_key = model_key
        self.model_id = MODELS[model_key]

        self.device = torch.device(
            "cuda" if torch.cuda.is_available()
            else "cpu"
        )

        print(f"\nLoading: {self.model_id}")
        print(f"Device: {self.device}")

        started = perf_counter()

        self.tokenizer = AutoTokenizer.from_pretrained(
            self.model_id,
            trust_remote_code=False
        )

        model_class = (
            AutoModelForSeq2SeqLM
            if model_key == "flan-t5"
            else AutoModelForCausalLM
        )

        self.model = model_class.from_pretrained(
            self.model_id,
            torch_dtype=torch.float32,
            use_safetensors=True,
            trust_remote_code=False
        )

        self.model.to(self.device)
        self.model.eval()

        self.revision = getattr(
            self.model.config,
            "_commit_hash",
            None
        )

        self.load_seconds = round(
            perf_counter() - started, 3
        )

        print(
            f"Model ready in {self.load_seconds} seconds."
        )

    def generate(self, prompt, max_new_tokens=64):

        torch = self.torch

        if self.model_key == "qwen":

            messages = [
                {
                    "role": "user",
                    "content": prompt
                }
            ]

            text = self.tokenizer.apply_chat_template(
                messages,
                tokenize=False,
                add_generation_prompt=True
            )

            inputs = self.tokenizer(
                text,
                return_tensors="pt",
                add_special_tokens=False,
                truncation=True,
                max_length=512
            )

        else:

            inputs = self.tokenizer(
                prompt,
                return_tensors="pt",
                truncation=True,
                max_length=512
            )

        inputs = {
            key: value.to(self.device)
            for key, value in inputs.items()
        }

        input_count = inputs["input_ids"].shape[-1]

        if self.device.type == "cuda":
            torch.cuda.synchronize()

        started = perf_counter()

        with torch.inference_mode():

            output = self.model.generate(
                **inputs,
                max_new_tokens=max_new_tokens,
                do_sample=False,
                pad_token_id=self.tokenizer.pad_token_id
            )

        if self.device.type == "cuda":
            torch.cuda.synchronize()

        latency = perf_counter() - started

        if self.model_key == "qwen":
            generated = output[0][input_count:]
        else:
            generated = output[0][1:]

        answer = self.tokenizer.decode(
            generated,
            skip_special_tokens=True
        ).strip()

        special_ids = set(
            self.tokenizer.all_special_ids
        )

        output_count = sum(
            token not in special_ids
            for token in generated.tolist()
        )

        return {
            "answer": answer,
            "latency_seconds": round(latency, 4),
            "input_tokens": int(input_count),
            "output_tokens": output_count
        }
