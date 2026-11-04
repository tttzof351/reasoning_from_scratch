"""Small CPU models and fixed responses for numerical training tests."""

from dataclasses import replace
import torch
from src.qwen3_06b import Qwen3Model, QWEN_CONFIG_06_B
from src.rl_common import Rollout


def tiny_model() -> Qwen3Model:
    return Qwen3Model(
        replace(
            QWEN_CONFIG_06_B,
            vocab_size=16,
            context_length=32,
            emb_dim=8,
            n_heads=2,
            n_kv_groups=1,
            head_dim=4,
            n_layers=1,
            hidden_dim=16,
            dtype=torch.float32,
        )
    )


class TinyTokenizer:
    eos_token_id = 15

    def encode(self, text: str) -> list[int]:
        return {"<think>": [5, 6], "</think>": [7, 8]}.get(text, [1, 2])

    def decode(self, ids: list[int]) -> str:
        return str(ids)


def fixed_rollouts() -> list[Rollout]:
    return [
        Rollout(
            token_ids=torch.tensor([1, 2, 3, 15]),
            prompt_length=2,
            response_text=r"\boxed{2}",
            stop_reason="eos",
        ),
        Rollout(
            token_ids=torch.tensor([1, 2, 4, 15]),
            prompt_length=2,
            response_text=r"\boxed{3}",
            stop_reason="eos",
        ),
    ]


def rollouts() -> list[Rollout]:
    return [
        Rollout(
            token_ids=torch.tensor([1, 2, 5, 6, 3, 7, 8, 15]),
            prompt_length=2,
            response_text=r"<think>reason</think>\boxed{2}",
            stop_reason="eos",
        ),
        Rollout(
            token_ids=torch.tensor([1, 2, 4, 15]),
            prompt_length=2,
            response_text=r"\boxed{3}",
            stop_reason="eos",
        ),
    ]
