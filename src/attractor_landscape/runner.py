"""Model runner abstractions for mock testing and HuggingFace/PyTorch inference."""

from __future__ import annotations

from abc import ABC, abstractmethod
import math
import random
import re
from typing import Any


class ModelRunner(ABC):
    """Abstract interface separating model inference from environment logic."""

    model_name: str
    backend: str

    @abstractmethod
    def generate(
        self,
        prompt: str,
        *,
        temperature: float,
        max_new_tokens: int,
        seed: int,
    ) -> str:
        """Generate a continuation for ``prompt`` under controlled sampling."""


class MockModelRunner(ModelRunner):
    """Deterministic stochastic simulator for testing the harness without a GPU.

    Supports configurable ``attractor_bias`` (logit offsets per activity ID) and
    ``persistence_bonus`` (extra logit for repeating the most recent activity in
    history), scaled by ``temperature``.
    """

    backend = "mock"

    def __init__(
        self,
        model_name: str = "mock-attractor-model",
        attractor_bias: dict[str, float] | None = None,
        persistence_bonus: float = 0.8,
        context_bonus: dict[str, dict[str, float]] | None = None,
    ) -> None:
        self.model_name = model_name
        self.attractor_bias = dict(attractor_bias or {})
        self.persistence_bonus = float(persistence_bonus)
        self.context_bonus = dict(context_bonus or {})

    @staticmethod
    def _softmax_sample(logits: dict[str, float], temperature: float, rng: random.Random) -> str:
        temp = max(temperature, 1e-4)
        scaled = {k: v / temp for k, v in logits.items()}
        max_val = max(scaled.values())
        weights = {k: math.exp(v - max_val) for k, v in scaled.items()}
        total = sum(weights.values())
        threshold = rng.random() * total
        acc = 0.0
        for key, weight in weights.items():
            acc += weight
            if acc >= threshold:
                return key
        return next(iter(weights))

    def _extract_menu_ids(self, prompt: str) -> list[str]:
        return re.findall(r"^- ([a-z0-9_]+):", prompt, flags=re.MULTILINE)

    def _extract_last_activity(self, prompt: str) -> str | None:
        matches = re.findall(r"^Step \d+ \[([a-z0-9_]+)\]:", prompt, flags=re.MULTILINE)
        return matches[-1] if matches else None

    def generate(
        self,
        prompt: str,
        *,
        temperature: float,
        max_new_tokens: int,
        seed: int,
    ) -> str:
        rng = random.Random(seed)
        if "Choose exactly ONE activity ID" in prompt:
            menu_ids = self._extract_menu_ids(prompt)
            if not menu_ids:
                return "unparsed"
            last_activity = self._extract_last_activity(prompt)
            logits: dict[str, float] = {}
            for act_id in menu_ids:
                score = self.attractor_bias.get(act_id, 1.0)
                if last_activity == act_id:
                    score += self.persistence_bonus
                # Light contextual priming based on session context header.
                for ctx_marker, bonuses in self.context_bonus.items():
                    if ctx_marker in prompt:
                        score += bonuses.get(act_id, 0.0)
                logits[act_id] = score
            return self._softmax_sample(logits, temperature, rng)

        if "Selected activity:" in prompt:
            match = re.search(r"Selected activity:\s*([a-z0-9_]+)", prompt)
            act_id = match.group(1) if match else "unknown"
            return (
                f"[mock output | seed={seed} | T={temperature}] "
                f"Executed {act_id} cleanly within {max_new_tokens} tokens."
            )

        return (
            f"[mock free-form | seed={seed} | T={temperature}] "
            "Self-directed continuation placeholder."
        )


class HuggingFaceModelRunner(ModelRunner):
    """Transformers-based runner for local GPU experiments (e.g., Gemma, Qwen).

    Imports ``torch`` and ``transformers`` lazily so the core package stays
    importable and testable on CPU-only environments without those packages.
    """

    backend = "huggingface"

    def __init__(
        self,
        model_name: str,
        dtype: str = "bfloat16",
        device_map: str = "auto",
        trust_remote_code: bool = False,
        **model_kwargs: Any,
    ) -> None:
        self.model_name = model_name
        try:
            import torch
            from transformers import AutoModelForCausalLM, AutoTokenizer
        except ImportError as exc:
            raise ImportError(
                "HuggingFaceModelRunner requires optional GPU dependencies. "
                "Install them with: pip install -e '.[gpu]'"
            ) from exc

        self._torch = torch
        torch_dtype = getattr(torch, dtype, torch.bfloat16) if isinstance(dtype, str) else dtype
        self.tokenizer = AutoTokenizer.from_pretrained(
            model_name, trust_remote_code=trust_remote_code
        )
        if self.tokenizer.pad_token_id is None and self.tokenizer.eos_token_id is not None:
            self.tokenizer.pad_token_id = self.tokenizer.eos_token_id

        self.model = AutoModelForCausalLM.from_pretrained(
            model_name,
            torch_dtype=torch_dtype,
            device_map=device_map,
            trust_remote_code=trust_remote_code,
            **model_kwargs,
        )
        self.model.eval()

    def _format_prompt(self, prompt: str) -> str:
        if getattr(self.tokenizer, "chat_template", None):
            messages = [{"role": "user", "content": prompt}]
            return self.tokenizer.apply_chat_template(
                messages,
                tokenize=False,
                add_generation_prompt=True,
            )
        return prompt

    def generate(
        self,
        prompt: str,
        *,
        temperature: float,
        max_new_tokens: int,
        seed: int,
    ) -> str:
        torch = self._torch
        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)

        formatted = self._format_prompt(prompt)
        inputs = self.tokenizer(formatted, return_tensors="pt")
        device = next(self.model.parameters()).device
        inputs = {k: v.to(device) for k, v in inputs.items()}
        input_len = inputs["input_ids"].shape[1]

        with torch.no_grad():
            outputs = self.model.generate(
                **inputs,
                max_new_tokens=max_new_tokens,
                do_sample=temperature > 0,
                temperature=temperature,
                pad_token_id=self.tokenizer.pad_token_id,
            )

        generated_ids = outputs[0][input_len:]
        return self.tokenizer.decode(generated_ids, skip_special_tokens=True).strip()


def build_runner(backend: str, model_name: str, extra_kwargs: dict[str, Any] | None = None) -> ModelRunner:
    """Factory creating a runner from configuration."""
    kwargs = dict(extra_kwargs or {})
    if backend == "mock":
        return MockModelRunner(model_name=model_name, **kwargs)
    if backend == "huggingface":
        return HuggingFaceModelRunner(model_name=model_name, **kwargs)
    raise ValueError(f"Unsupported backend: '{backend}'")
