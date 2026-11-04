"""Sampling, response logprobs and small helpers shared by the RL examples."""

from __future__ import annotations

import copy
from dataclasses import dataclass
import json
import math
from pathlib import Path
from typing import NotRequired, TypedDict

import torch
from torch.nn import functional as F

if __package__:
    from .qwen3_06b import KVCache, Qwen3Model
    from .math_types import MathExample, Tokenizer, StopReason, JsonObject
else:
    from qwen3_06b import KVCache, Qwen3Model
    from math_types import MathExample, Tokenizer, StopReason, JsonObject


@dataclass
class Rollout:
    token_ids: torch.Tensor  # [TOTAL_SEQ], prompt + response, including generated EOS
    prompt_length: int
    response_text: str
    stop_reason: StopReason


class SampleRecord(TypedDict):
    text: str
    token_ids: list[int]
    extracted: str
    correctness_reward: float
    reward: float
    generated_tokens: int
    stop_reason: StopReason
    format_reward: NotRequired[float]
    format_bonus: NotRequired[float]
    repetition_score: NotRequired[float]
    repetition_penalty: NotRequired[float]
    verification_status: NotRequired[str]


class RatioMetrics(TypedDict):
    ratio_sample_count: int
    policy_ratio: float | None
    policy_ratio_clipped: float | None
    policy_ratio_min: float | None
    policy_ratio_max: float | None
    ratio_outside_clip_fraction: float | None
    clipped_objective_fraction: float | None


class AdvantageMetrics(TypedDict):
    advantage_mean: float | None
    advantage_std: float | None
    advantage_mean_abs: float | None
    advantage_min: float | None
    advantage_max: float | None
    advantage_positive_fraction: float | None
    advantage_negative_fraction: float | None
    advantage_zero_fraction: float | None
    zero_advantage_group_fraction: float | None
    advantage_sample_count: int
    advantage_group_count: int


class GroupMetrics(TypedDict):
    loss: float
    rewards: list[float]
    mean_reward: float
    advantages: list[float]
    zero_advantage: bool
    skipped: bool
    samples: list[SampleRecord]
    grad_norm: NotRequired[float | None]
    mean_correctness_reward: NotRequired[float]
    format_rate: NotRequired[float]
    repetition_rate: NotRequired[float]
    mean_repetition_penalty: NotRequired[float]
    seconds: NotRequired[float]
    sampling_seconds: NotRequired[float]
    reward_seconds: NotRequired[float]
    old_logprob_seconds: NotRequired[float]
    forward_backward_seconds: NotRequired[float]


class AdvancedGroupMetrics(GroupMetrics):
    policy_ratio: float | None
    ratio_outside_clip_fraction: float | None


class ExperimentalGroupMetrics(GroupMetrics, RatioMetrics, AdvantageMetrics):
    pass


class UpdateMetrics(RatioMetrics, AdvantageMetrics):
    groups: list[ExperimentalGroupMetrics]
    skipped: bool
    grad_norm: float | None
    learning_rate: float
    loss: float
    repetition_rate: float
    mean_repetition_penalty: float
    zero_gradient: NotRequired[bool]
    gradient_clip_scale: NotRequired[float]
    relative_parameter_change: NotRequired[float]
    changed_parameter_fraction: NotRequired[float]


class TokenTotals(TypedDict):
    cumulative_generated_tokens: int
    cumulative_train_tokens: int


def top_p_filter(probs: torch.Tensor, top_p: float) -> torch.Tensor:  # [..., VOCAB]
    """Keep the smallest sorted prefix whose cumulative mass reaches top_p."""
    sorted_probs, indices = probs.sort(descending=True, dim=-1)
    remove = sorted_probs.cumsum(dim=-1) > top_p
    remove[..., 1:] = remove[..., :-1].clone()
    remove[..., 0] = False
    sorted_probs = sorted_probs.masked_fill(remove, 0)
    filtered = torch.zeros_like(probs).scatter(-1, indices, sorted_probs)
    return filtered / filtered.sum(dim=-1, keepdim=True)


@torch.no_grad()
def sample_response(
    model: Qwen3Model,
    tokenizer: Tokenizer,
    prompt: str,
    *,
    max_new_tokens: int = 512,
    temperature: float = 0.8,
    top_p: float = 0.9,
) -> Rollout:
    if max_new_tokens < 1 or not math.isfinite(temperature) or temperature <= 0:
        raise ValueError("Positive max_new_tokens and finite temperature required")
    if not 0 < top_p <= 1:
        raise ValueError("top_p must be in (0, 1]")
    prompt_ids = tokenizer.encode(prompt)
    # Training forward uses all but the final token as input.
    if not prompt_ids or len(prompt_ids) + max_new_tokens - 1 > model.cfg.context_length:
        raise ValueError("Empty prompt or prompt + generation exceeds context length")
    device = next(model.parameters()).device
    inputs = torch.tensor([prompt_ids], device=device, dtype=torch.long)
    was_training = model.training
    model.eval()
    model.reset_decode_position()
    generated = []
    reason = "max_new_tokens"
    try:
        cache = KVCache(model.cfg.n_layers)
        logits = model(inputs, cache=cache)[:, -1]  # [1, VOCAB]
        for step in range(max_new_tokens):
            probs = top_p_filter(torch.softmax(logits.float() / temperature, -1), top_p=top_p)
            next_token = torch.multinomial(probs, 1)  # [1, 1]
            token = next_token.item()
            generated.append(token)
            if token == tokenizer.eos_token_id:
                reason = "eos"
                break
            if step + 1 < max_new_tokens:
                logits = model(next_token, cache=cache)[:, -1]
        return Rollout(
            token_ids=torch.tensor(prompt_ids + generated, device=device),
            prompt_length=len(prompt_ids),
            response_text=tokenizer.decode(generated),
            stop_reason=reason,
        )
    finally:
        model.reset_decode_position()
        model.train(was_training)


def sequence_logprob(
    model: Qwen3Model,
    token_ids: torch.Tensor,  # [TOTAL_SEQ], prompt + response
    prompt_length: int,
) -> torch.Tensor:  # [], sum over response targets
    """Sum response logprobs; predict EOS too, never score prompt targets."""
    if token_ids.ndim != 1 or not 1 <= prompt_length < token_ids.numel():
        raise ValueError("Expected a 1D sequence with nonempty prompt and response")
    logits = model(token_ids[:-1].unsqueeze(0))[
        0, prompt_length - 1 :
    ].float()  # [RESPONSE_SEQ, VOCAB]
    targets = token_ids[prompt_length:]  # [RESPONSE_SEQ]
    return -F.cross_entropy(logits, targets, reduction="sum")


def group_advantages(rewards: torch.Tensor) -> torch.Tensor:  # [GROUP] -> [GROUP]
    if rewards.ndim != 1 or rewards.numel() < 2:
        raise ValueError("Expected at least two rewards")
    return ((rewards - rewards.mean()) / (rewards.std() + 1e-4)).detach()


@dataclass
class PreparedTrainData:
    examples: list[MathExample]
    skipped_answer_ids: list[str | int]


def clean_train_data(rows: list[MathExample]) -> PreparedTrainData:
    if not rows:
        raise ValueError("Training dataset is empty")
    clean, skipped = [], []
    for index, row in enumerate(rows):
        if (
            not isinstance(row, dict)
            or not isinstance(row.get("problem"), str)
            or not row["problem"].strip()
        ):
            raise ValueError(f"Invalid problem at row {index}")
        if not isinstance(row.get("answer"), str):
            raise ValueError(f"Invalid answer at row {index}")
        if not row["answer"].strip():
            skipped.append(row.get("unique_id", index))
        else:
            clean.append(row)
    if not clean:
        raise ValueError("No usable training examples")
    return PreparedTrainData(examples=clean, skipped_answer_ids=skipped)


def write_json(path: str | Path, data: JsonObject) -> None:
    with Path(path).open("w", encoding="utf-8") as handle:
        json.dump(data, handle, indent=2, ensure_ascii=False, allow_nan=False)
        handle.write("\n")


def record_token_counts(metrics: GroupMetrics, report: TokenTotals) -> None:
    """Count response targets once per update, not forward/backward FLOPs.

    EOS counts, prompt/evaluation tokens do not. A zero-advantage group still
    counts if backward was executed; an explicitly skipped group does not.
    """
    generated = sum(sample["generated_tokens"] for sample in metrics["samples"])
    trained = 0 if metrics["skipped"] else generated
    metrics["generated_tokens"] = generated
    metrics["train_tokens"] = trained
    for key, count in (
        ("cumulative_generated_tokens", generated),
        ("cumulative_train_tokens", trained),
    ):
        report[key] += count
        metrics[key] = report[key]


def render_thinking_prompt(problem: str) -> str:
    return (
        "You are a helpful math assistant.\n"
        "When solving the problem, first write your reasoning inside <think> and </think> tags.\n"
        "Then write the final result on a new line in the exact format:\n"
        "\\boxed{ANSWER}\n\n"
        f"Question:\n{problem}\n\nAnswer:"
    )


def thinking_format_score(response_text: str) -> float:
    """Reward exactly one nonempty thinking block in the decoded continuation.

    Base BPE can generate the same marker with different token sequences,
    including tokens merged with surrounding whitespace. Matching text avoids
    dependence on one canonical tokenization. Unlike the author's first-tag
    check, reject empty/whitespace-only, repeated, nested and unbalanced blocks.
    This checks structure, not the correctness of the reasoning inside it.
    """
    opening, closing = "<think>", "</think>"
    if response_text.count(opening) != 1 or response_text.count(closing) != 1:
        return 0.0
    content_start = response_text.find(opening) + len(opening)
    content_end = response_text.find(closing)
    if content_end < content_start:
        return 0.0
    return float(bool(response_text[content_start:content_end].strip()))


def clone_frozen_policy(model: Qwen3Model) -> Qwen3Model:
    result = copy.deepcopy(model).eval()
    result.requires_grad_(False)
    result.reset_decode_position()
    return result
