# Copyright (c) Sebastian Raschka
# SPDX-License-Identifier: Apache-2.0
# Adapted from ch07/03_rlvr_grpo_scripts_advanced/7_4_plus_clip_ratio.py
# and 7_6_plus_format_reward.py at:
# https://github.com/rasbt/reasoning-from-scratch/tree/
# a788466dc85cfe8617b6c0b809ed4ab9084485de
# License: ../licenses/reasoning-from-scratch-LICENSE

r"""GRPO с token-level clipped ratio и накоплением градиентов, без KL.

Режим эксперимента 29 октября 2026: Base tokenizer, thinking-промпт,
условный бонус за формат, штраф за повторы и cosine scheduler.
Reward = correctness + correctness * format_weight * format_score
         - repetition_penalty_weight * repetition_score.
Format: ровно один непустой блок <think>...</think> в decoded response.
Повторы: точные окна из 8 слов, минимум 64 слова, первые два появления
бесплатны; excess fraction до 0.3 не штрафуется, далее score = (fraction-0.3)/0.7.

Блок содержит K задач (gradient_accumulation_steps). Перед блоком копируем
current в frozen old. Каждая из inner_epochs итераций генерирует НОВЫЕ
G ответов old для каждой задачи. Old фиксирована на весь блок.
A_i = (r_i - mean(r)) / (sample_std(r) + 1e-4), отдельно внутри каждой задачи.
rho_it = exp(logp_current_it - detach(logp_old_it)).
L_it = -min(rho_it * A_i, clamp(rho_it, 1-eps, 1+eps) * A_i).
Loss усредняется по токенам ответа, затем по G ответам и фактическим K задачам.
EOS включён; prompt/padding исключены. Advantage общий для всех токенов ответа.
Backward по микробатчам; один gradient clipping и AdamW на внутреннюю итерацию.
Группы с нулевыми advantages пропускают backward, оставаясь в знаменателе K.
Если пропущены все группы, optimizer и scheduler не продвигаются.

rollout_batch_size — параллельные ответы одной задачи; logprob_batch_size —
физический batch forward/backward. Sampling: temperature/top-p, loss: исходные
logprobs. Физический batch генерации влияет на расход RNG и воспроизводимость.
--steps считает задачи. Граница eval завершает блок накопления.
Cosine с warmup считает выполненные optimizer steps; lr_decay_updates включает
warmup, после горизонта LR остаётся минимальным. Defaults: горизонт 1200.

Verifier работает в CPU worker с лимитами 5 секунд / 512 MiB; сбой даёт
correctness_reward=0 и запись в verification_failures.jsonl. --diagnostics
записывает RSS/фазы и измеряет изменение весов, используя дополнительную копию.
Основной процесс не ограничивается по RAM. Checkpoints: только best и last.
Для короткой проверки: --eval-every 0 --no-eval-after --no-save-checkpoints.

uv run python -m src.train_rl_exp --steps 50 --clip-eps 0.2 --eval-before
"""

from __future__ import annotations

import argparse
from collections import Counter
from dataclasses import asdict, dataclass
from datetime import datetime
import json
import math
import os
from pathlib import Path
import random
import time

import torch
import torch.nn.functional as F

if __package__:
    from .rl_memory import MemoryMonitor, read_process_memory
    from .rl_verifier import BoundedVerifier
    from .qwen3_06b import DEFAULT_WEIGHTS_PATH, KVCache, Qwen3Model, load_model, synchronize_device
    from .tokenizer import Qwen3Tokenizer, DEFAULT_TOKENIZER_PATH
    from .verify_math_500 import (
        DEFAULT_DATASET_PATH,
        evaluate_math500,
        load_math_examples,
        verify_response,
        Verifier,
    )
else:
    from rl_memory import MemoryMonitor, read_process_memory
    from rl_verifier import BoundedVerifier
    from qwen3_06b import DEFAULT_WEIGHTS_PATH, KVCache, Qwen3Model, load_model, synchronize_device
    from tokenizer import Qwen3Tokenizer, DEFAULT_TOKENIZER_PATH
    from verify_math_500 import (
        DEFAULT_DATASET_PATH,
        evaluate_math500,
        load_math_examples,
        verify_response,
        Verifier,
    )


if __package__:
    from .rl_common import (
        ExperimentalGroupMetrics,
        UpdateMetrics,
        RatioMetrics,
        AdvantageMetrics,
        Rollout,
        top_p_filter,
        sample_response,
        group_advantages,
        clean_train_data,
        write_json,
        record_token_counts,
        render_thinking_prompt,
        thinking_format_score,
        clone_frozen_policy,
    )
    from .rl_plots import render_experimental_training_plot as render_training_plot
    from .math_types import MathExample, Tokenizer, JsonObject
else:
    from rl_common import (
        ExperimentalGroupMetrics,
        UpdateMetrics,
        RatioMetrics,
        AdvantageMetrics,
        Rollout,
        top_p_filter,
        sample_response,
        group_advantages,
        clean_train_data,
        write_json,
        record_token_counts,
        render_thinking_prompt,
        thinking_format_score,
        clone_frozen_policy,
    )
    from rl_plots import render_experimental_training_plot as render_training_plot
    from math_types import MathExample, Tokenizer, JsonObject


ROOT = Path(__file__).resolve().parents[1]


def repetition_score(response_text: str) -> float:
    """Excess exact 8-word repeats; two occurrences are free. Words = str.split()."""
    words = response_text.split()
    if len(words) < 64:
        return 0.0
    counts = Counter(tuple(words[i : i + 8]) for i in range(len(words) - 7))
    repeated_fraction = sum(max(0, count - 2) for count in counts.values()) / (len(words) - 7)
    return max(0.0, (repeated_fraction - 0.3) / 0.7)


@dataclass(frozen=True)
class TrainConfig:
    steps: int = 50
    inner_epochs: int = 2
    gradient_accumulation_steps: int = 5
    rollout_batch_size: int = 1
    logprob_batch_size: int = 1
    diagnostics: bool = False
    verifier_timeout_seconds: float = 5.0
    verifier_memory_mib: int = 512
    warmup_updates: int = 0
    min_lr_ratio: float = 0.1
    lr_decay_updates: int = 1200
    clip_eps: float = 10.0
    format_reward_weight: float = 1.0
    repetition_penalty_weight: float = 0.0
    plot_every: int = 10
    num_rollouts: int = 8
    max_new_tokens: int = 512
    temperature: float = 0.8
    top_p: float = 0.9
    learning_rate: float = 1e-5
    weight_decay: float = 0.01
    max_grad_norm: float = 1.0
    seed: int = 42
    shuffle: bool = False
    eval_every: int = 50
    eval_before: bool = False
    eval_after: bool = True
    eval_max_new_tokens: int = 2048
    checkpoint_every: int = 5
    save_checkpoints: bool = True

    def to_report(self) -> JsonObject:
        return {
            **asdict(self),
            "skip_zero_advantage_updates": True,
            "thinking_prompt": True,
            "conditional_format_reward": True,
            "compile_logprobs": False,
            "ram_limit_gib": 0.0,
            "lr_schedule": "cosine",
            "ratio_level": "token",
            "loss_normalization": "response",
            "advantage_normalization": "std",
        }

    def validate(self) -> None:
        for name in (
            "steps",
            "num_rollouts",
            "max_new_tokens",
            "eval_max_new_tokens",
            "inner_epochs",
            "gradient_accumulation_steps",
            "rollout_batch_size",
            "logprob_batch_size",
        ):
            if getattr(self, name) < 1:
                raise ValueError(f"{name} must be positive")
        if self.plot_every < 1:
            raise ValueError("plot_every must be positive")
        if self.num_rollouts < 2:
            raise ValueError("num_rollouts must be >= 2")
        for name in (
            "temperature",
            "learning_rate",
            "max_grad_norm",
            "clip_eps",
            "verifier_timeout_seconds",
        ):
            if not math.isfinite(getattr(self, name)) or getattr(self, name) <= 0:
                raise ValueError(f"{name} must be finite and positive")
        for name in ("weight_decay", "format_reward_weight", "repetition_penalty_weight"):
            if not math.isfinite(getattr(self, name)) or getattr(self, name) < 0:
                raise ValueError(f"{name} must be finite and nonnegative")
        if not 0 < self.top_p <= 1:
            raise ValueError("top_p must be in (0, 1]")
        if self.eval_every < 0 or self.checkpoint_every < 0:
            raise ValueError("eval_every and checkpoint_every must be nonnegative")
        if self.warmup_updates < 0:
            raise ValueError("warmup_updates must be nonnegative")
        if not 0 <= self.min_lr_ratio <= 1:
            raise ValueError("Invalid learning-rate schedule")
        if self.lr_decay_updates <= self.warmup_updates + 1:
            raise ValueError("lr_decay_updates must exceed warmup_updates + 1")
        if self.verifier_memory_mib < 128:
            raise ValueError("verifier_memory_mib must be at least 128")


@torch.no_grad()
def sample_responses(
    model: Qwen3Model,
    tokenizer: Tokenizer,
    prompt: str,
    *,
    count: int,
    max_new_tokens: int,
    temperature: float,
    top_p: float,
) -> list[Rollout]:
    """Parallel independent responses to ONE prompt; finished rows are masked.

    Batched RNG consumption differs from serial sampling even with the same seed.
    EOS belongs to the response, padding after EOS does not. No left padding or
    position/attention-mask changes are needed because the prompt is shared.
    """
    if count == 1:
        return [
            sample_response(
                model,
                tokenizer,
                prompt,
                max_new_tokens=max_new_tokens,
                temperature=temperature,
                top_p=top_p,
            )
        ]
    prompt_ids = tokenizer.encode(prompt)
    if not prompt_ids or len(prompt_ids) + max_new_tokens - 1 > model.cfg.context_length:
        raise ValueError("Empty prompt or prompt + generation exceeds context length")
    device = next(model.parameters()).device
    inputs = torch.tensor(prompt_ids, device=device).expand(count, -1)  # [BATCH, PROMPT_SEQ]
    eos = tokenizer.eos_token_id
    done = torch.zeros(count, device=device, dtype=torch.bool)  # [BATCH]
    generated = []
    was_training = model.training
    model.eval()
    model.reset_decode_position()
    try:
        cache = KVCache(len(model.trf_blocks))
        logits = model(inputs, cache=cache)[:, -1]
        for step in range(max_new_tokens):
            probs = top_p_filter(torch.softmax(logits.float() / temperature, -1), top_p=top_p)
            next_ids = torch.multinomial(probs, 1)  # [BATCH, 1]
            if eos is not None:
                next_ids = next_ids.masked_fill(done[:, None], eos)
                done |= next_ids[:, 0] == eos
            generated.append(next_ids[:, 0])
            if eos is not None and bool(done.all()):
                break
            if step + 1 < max_new_tokens:
                logits = model(next_ids, cache=cache)[:, -1]
        result = []
        for response in torch.stack(generated, dim=1).tolist():
            reason = "max_new_tokens"
            if eos is not None and eos in response:
                response = response[: response.index(eos) + 1]
                reason = "eos"
            result.append(
                Rollout(
                    token_ids=torch.tensor(prompt_ids + response, device=device),
                    prompt_length=len(prompt_ids),
                    response_text=tokenizer.decode(response),
                    stop_reason=reason,
                )
            )
        return result
    finally:
        model.reset_decode_position()
        model.train(was_training)


@dataclass
class TokenLogprobs:
    values: torch.Tensor  # [BATCH, TOKEN_POS], masked entries are zero
    response_mask: torch.Tensor  # [BATCH, TOKEN_POS], includes EOS, excludes prompt/padding


@dataclass
class TaskBatchItem:
    task_step: int
    dataset_index: int
    example: MathExample


def response_token_logprobs(model: Qwen3Model, rollouts: list[Rollout]) -> TokenLogprobs:
    """Return [B, T] token logprobs and response mask, including EOS."""
    length = max(r.token_ids.numel() - 1 for r in rollouts)
    device = next(model.parameters()).device
    inputs = torch.zeros((len(rollouts), length), device=device, dtype=torch.long)
    targets = torch.full_like(inputs, -100)  # [BATCH, SEQ], -100 ignores prompt/padding
    for i, r in enumerate(rollouts):
        if not 1 <= r.prompt_length < r.token_ids.numel():
            raise ValueError("Nonempty prompt and response required")
        n = r.token_ids.numel() - 1
        inputs[i, :n] = r.token_ids[:-1]
        targets[i, r.prompt_length - 1 : n] = r.token_ids[r.prompt_length :]
    logits = model(inputs)  # [BATCH, SEQ, VOCAB]
    # Keep vocabulary as the last contiguous dimension. Channel-first CE on
    # [B, V, T] is substantially slower for this large vocabulary on CUDA.
    first_response = min(r.prompt_length for r in rollouts) - 1
    selected = logits[:, first_response:].float()  # [BATCH, TOKEN_POS, VOCAB]
    losses = F.cross_entropy(
        selected.reshape(-1, selected.shape[-1]),
        targets[:, first_response:].reshape(-1),
        reduction="none",
        ignore_index=-100,
    ).reshape(len(rollouts), -1)
    return TokenLogprobs(values=-losses, response_mask=targets[:, first_response:] != -100)


def learning_rate_for_update(config: TrainConfig, update: int) -> float:
    """1-based actual optimizer update; skipped batches do not advance warmup."""
    if config.warmup_updates and update <= config.warmup_updates:
        return config.learning_rate * update / config.warmup_updates
    planned_updates = config.lr_decay_updates
    progress = min(
        1.0,
        max(
            0.0,
            (update - config.warmup_updates - 1)
            / max(1, planned_updates - config.warmup_updates - 1),
        ),
    )
    return config.learning_rate * (
        config.min_lr_ratio + (1 - config.min_lr_ratio) * 0.5 * (1 + math.cos(math.pi * progress))
    )


def clipped_token_loss(
    logprobs: torch.Tensor,  # [BATCH, TOKEN_POS]
    advantages: torch.Tensor,  # [BATCH]
    old_logprobs: torch.Tensor,  # [BATCH, TOKEN_POS]
    clip_eps: float,
    response_mask: torch.Tensor,  # [BATCH, TOKEN_POS], True includes the target
) -> tuple[torch.Tensor, torch.Tensor]:  # loss [BATCH], ratio [BATCH, TOKEN_POS]
    """Clipped token objective, averaged over each response including EOS."""
    ratio = (logprobs - old_logprobs.detach()).exp()
    if not torch.isfinite(ratio).all():
        difference = (logprobs - old_logprobs.detach()).detach()
        raise FloatingPointError(
            f"Non-finite policy ratio; log-ratio range "
            f"[{difference.min().item()}, {difference.max().item()}]; weights were not updated"
        )
    adv = advantages.detach()
    adv = adv[:, None]  # [BATCH, 1], shared across response tokens
    loss = -torch.minimum(ratio * adv, ratio.clamp(1 - clip_eps, 1 + clip_eps) * adv)
    denominator = response_mask.sum(dim=1)  # [BATCH], actual response lengths including EOS
    loss = loss.masked_fill(~response_mask, 0).sum(dim=1) / denominator  # [BATCH]
    return loss, ratio


RATIO_MEAN_FIELDS = (
    "policy_ratio",
    "policy_ratio_clipped",
    "ratio_outside_clip_fraction",
    "clipped_objective_fraction",
)


ADVANTAGE_FIELDS = (
    "advantage_mean",
    "advantage_std",
    "advantage_mean_abs",
    "advantage_min",
    "advantage_max",
    "advantage_positive_fraction",
    "advantage_negative_fraction",
    "advantage_zero_fraction",
    "zero_advantage_group_fraction",
    "advantage_sample_count",
    "advantage_group_count",
)


def summarize_advantages(groups: list[list[float]]) -> AdvantageMetrics:
    """Describe actual advantages, including zero-signal/skipped groups.

    Std uses population variance (denominator N). Pool the original values,
    not group stds. Signs and all-zero groups use exact zero, as in training.
    This is logging only: never renormalize advantages across tasks.
    """
    groups = [group for group in groups if group]
    values = [a for group in groups for a in group]
    if not values:
        return {
            **{key: None for key in ADVANTAGE_FIELDS},
            "advantage_sample_count": 0,
            "advantage_group_count": 0,
        }
    count = len(values)
    mean = math.fsum(values) / count
    return {
        "advantage_mean": mean,
        "advantage_std": math.sqrt(math.fsum((a - mean) ** 2 for a in values) / count),
        "advantage_mean_abs": math.fsum(abs(a) for a in values) / count,
        "advantage_min": min(values),
        "advantage_max": max(values),
        "advantage_positive_fraction": sum(a > 0 for a in values) / count,
        "advantage_negative_fraction": sum(a < 0 for a in values) / count,
        "advantage_zero_fraction": sum(a == 0 for a in values) / count,
        "zero_advantage_group_fraction": sum(all(a == 0 for a in group) for group in groups)
        / len(groups),
        "advantage_sample_count": count,
        "advantage_group_count": len(groups),
    }


def summarize_ratios(ratios: list[float], advantages: list[float], clip_eps: float) -> RatioMetrics:
    """Pre-update ratios; mean(clamp(ratio)) is NOT clamp(mean(ratio)).

    Clamping a ratio is different from selecting the constant branch of the
    PPO minimum, which also depends on the advantage sign. Zero-A samples
    remain in the denominator but never count as clipped objective terms.
    """
    count = len(ratios)
    if not count:
        return {
            "ratio_sample_count": 0,
            "policy_ratio_min": None,
            "policy_ratio_max": None,
            **{key: None for key in RATIO_MEAN_FIELDS},
        }
    lower, upper = 1 - clip_eps, 1 + clip_eps
    return {
        "ratio_sample_count": count,
        "policy_ratio": sum(ratios) / count,
        "policy_ratio_clipped": sum(min(upper, max(lower, r)) for r in ratios) / count,
        "policy_ratio_min": min(ratios),
        "policy_ratio_max": max(ratios),
        "ratio_outside_clip_fraction": sum(r < lower or r > upper for r in ratios) / count,
        "clipped_objective_fraction": sum(
            (a > 0 and r > upper) or (a < 0 and r < lower) for r, a in zip(ratios, advantages)
        )
        / count,
    }


def aggregate_ratio_metrics(groups: list[RatioMetrics]) -> RatioMetrics:
    """Weight groups by measured ratio count (responses or tokens); exclude skips."""
    measured = [g for g in groups if g["ratio_sample_count"]]
    count = sum(g["ratio_sample_count"] for g in measured)
    if not count:
        return summarize_ratios([], [], clip_eps=0.0)
    return {
        "ratio_sample_count": count,
        "policy_ratio_min": min(g["policy_ratio_min"] for g in measured),
        "policy_ratio_max": max(g["policy_ratio_max"] for g in measured),
        **{
            key: sum(g[key] * g["ratio_sample_count"] for g in measured) / count
            for key in RATIO_MEAN_FIELDS
        },
    }


def accumulate_task_gradients(
    model: Qwen3Model,
    tokenizer: Tokenizer,
    example: MathExample,
    config: TrainConfig,
    *,
    old_policy: Qwen3Model,
    num_tasks_in_update: int,
    monitor: MemoryMonitor | None = None,
    verifier: Verifier = verify_response,
) -> ExperimentalGroupMetrics:
    """Sample one task and add its gradient / num_tasks_in_update; never step or clear grads.

    Return the unscaled per-group loss for comparable logging. The caller owns
    gradient cleanup, clipping and the optimizer step across all task groups.
    """
    old_policy.eval()
    prompt = render_thinking_prompt(example["problem"])
    # Validate the reference before generating potentially expensive rollouts.
    verify_response("", expected_answer=example["answer"], require_boxed=True)
    device = next(model.parameters()).device
    was_training = model.training
    model.eval()
    try:
        if monitor:
            monitor.record_phase(
                "sampling",
                unique_id=example.get("unique_id"),
                problem=example["problem"],
                rollout_index=None,
            )
        samples, rewards, rollouts = [], [], []
        timings = {}
        synchronize_device(device)
        tick = time.perf_counter()
        for start in range(0, config.num_rollouts, config.rollout_batch_size):
            rollouts.extend(
                sample_responses(
                    old_policy,
                    tokenizer,
                    prompt,
                    count=min(config.rollout_batch_size, config.num_rollouts - start),
                    max_new_tokens=config.max_new_tokens,
                    temperature=config.temperature,
                    top_p=config.top_p,
                )
            )
        synchronize_device(device)
        timings["sampling_seconds"] = time.perf_counter() - tick
        tick = time.perf_counter()
        for rollout_index, roll in enumerate(rollouts):
            if monitor:
                monitor.record_verification_input(roll.response_text, example["answer"])
                monitor.record_phase("verification", rollout_index=rollout_index)
            verification = verifier(
                roll.response_text, expected_answer=example["answer"], require_boxed=True
            )
            if monitor:
                monitor.record_phase("repetition_reward")
            response_ids = roll.token_ids[roll.prompt_length :].tolist()
            format_score = thinking_format_score(roll.response_text)
            bonus = config.format_reward_weight * format_score
            bonus *= verification.reward
            repetition = repetition_score(roll.response_text)
            penalty = config.repetition_penalty_weight * repetition
            rewards.append(verification.reward + bonus - penalty)
            samples.append(
                {
                    "text": roll.response_text,
                    "token_ids": response_ids,
                    "extracted": verification.extracted,
                    "verification_status": getattr(verification, "verification_status", "ok"),
                    "correctness_reward": verification.reward,
                    "format_reward": format_score,
                    "format_bonus": bonus,
                    "repetition_score": repetition,
                    "repetition_penalty": penalty,
                    "reward": rewards[-1],
                    "generated_tokens": len(response_ids),
                    "stop_reason": roll.stop_reason,
                }
            )
        advantages = group_advantages(torch.tensor(rewards, device=device))  # [GROUP]
        zero_adv = bool((advantages == 0).all())
        skipped = zero_adv
        timings["reward_seconds"] = time.perf_counter() - tick
        loss_total = 0.0
        ratio_values = []
        ratio_advantages = []
        timings["old_logprob_seconds"] = 0.0
        timings["forward_backward_seconds"] = 0.0
        if not skipped:
            if monitor:
                monitor.record_phase("old_logprobs")
            synchronize_device(device)
            tick = time.perf_counter()
            with torch.no_grad():
                old_logprob_batches = [
                    response_token_logprobs(
                        old_policy, rollouts[start : start + config.logprob_batch_size]
                    )
                    for start in range(0, len(rollouts), config.logprob_batch_size)
                ]
            synchronize_device(device)
            timings["old_logprob_seconds"] = time.perf_counter() - tick
            tick = time.perf_counter()
            if monitor:
                monitor.record_phase("forward_backward")
            for chunk, start in enumerate(range(0, len(rollouts), config.logprob_batch_size)):
                microbatch = rollouts[start : start + config.logprob_batch_size]
                microbatch_advantages = advantages[start : start + len(microbatch)]  # [BATCH]
                current = response_token_logprobs(model, microbatch)
                logps, mask = current.values, current.response_mask
                old_logps = old_logprob_batches[chunk].values
                losses, ratios = clipped_token_loss(
                    logprobs=logps,
                    advantages=microbatch_advantages,
                    old_logprobs=old_logps,
                    clip_eps=config.clip_eps,
                    response_mask=mask,
                )
                loss = losses.sum() / config.num_rollouts
                if not torch.isfinite(loss):
                    raise FloatingPointError("Non-finite loss; weights were not updated")
                (loss / num_tasks_in_update).backward()
                loss_total += loss.detach().item()
                ratio_values.extend(ratios.detach()[mask].tolist())
                ratio_advantages.extend(
                    microbatch_advantages[:, None].expand_as(ratios)[mask].tolist()
                )
            synchronize_device(device)
            timings["forward_backward_seconds"] = time.perf_counter() - tick
        advantage_values = advantages.tolist()
        return {
            "loss": loss_total,
            **summarize_ratios(ratio_values, ratio_advantages, clip_eps=config.clip_eps),
            **summarize_advantages([advantage_values]),
            "mean_correctness_reward": sum(s["correctness_reward"] for s in samples) / len(samples),
            "format_rate": sum(s["format_reward"] for s in samples) / len(samples),
            "repetition_rate": sum(s["repetition_score"] > 0 for s in samples) / len(samples),
            "mean_repetition_penalty": sum(s["repetition_penalty"] for s in samples) / len(samples),
            "rewards": rewards,
            "mean_reward": sum(rewards) / len(rewards),
            "advantages": advantage_values,
            "zero_advantage": zero_adv,
            "skipped": skipped,
            "samples": samples,
            **timings,
        }
    finally:
        model.reset_decode_position()
        model.train(was_training)


def train_on_task_batch(
    model: Qwen3Model,
    tokenizer: Tokenizer,
    examples: list[MathExample],
    optimizer: torch.optim.Optimizer,
    config: TrainConfig,
    *,
    old_policy: Qwen3Model,
    monitor: MemoryMonitor | None = None,
    verifier: Verifier = verify_response,
) -> UpdateMetrics:
    """One optimizer update over a batch of task groups, accumulated sequentially.

    Zero-advantage groups retain their zero contribution to the batch mean.
    A final/short batch uses its actual size, not the configured maximum.
    """
    config.validate()
    if not examples:
        raise ValueError("Accumulation batch must contain at least one task")
    if old_policy is model or any(p.requires_grad for p in old_policy.parameters()):
        raise ValueError("old_model must be a separate frozen policy")
    optimizer.zero_grad(set_to_none=True)
    groups = []
    try:
        device = next(model.parameters()).device
        for example in examples:
            synchronize_device(device)
            tick = time.perf_counter()
            metrics = accumulate_task_gradients(
                model,
                tokenizer,
                example,
                config=config,
                old_policy=old_policy,
                num_tasks_in_update=len(examples),
                monitor=monitor,
                verifier=verifier,
            )
            synchronize_device(device)
            metrics["seconds"] = time.perf_counter() - tick
            groups.append(metrics)
        skipped = all(group["skipped"] for group in groups)
        grad_norm = None
        diagnostics = {}
        if not skipped:
            if monitor:
                monitor.record_phase("optimizer_step")
            grad_norm = float(
                torch.nn.utils.clip_grad_norm_(
                    model.parameters(), max_norm=config.max_grad_norm, error_if_nonfinite=True
                )
            )
            diagnostics["zero_gradient"] = grad_norm == 0.0
            diagnostics["gradient_clip_scale"] = min(1.0, config.max_grad_norm / (grad_norm + 1e-6))
            before = [p.detach().clone() for p in model.parameters()] if config.diagnostics else []
            optimizer.step()
            if config.diagnostics:
                with torch.no_grad():
                    deltas, norms, changed, sizes = [], [], [], []
                    for p, b in zip(model.parameters(), before):
                        deltas.append((p.float() - b.float()).square().sum())
                        norms.append(b.float().square().sum())
                        changed.append((p != b).sum())
                        sizes.append(p.numel())
                    relative = torch.stack(deltas).sum().sqrt() / torch.stack(norms).sum().sqrt()
                    if not torch.isfinite(relative):
                        raise FloatingPointError("Non-finite weights after optimizer step")
                    diagnostics["relative_parameter_change"] = relative.item()
                    diagnostics["changed_parameter_fraction"] = (
                        torch.stack(changed).sum() / sum(sizes)
                    ).item()
        return {
            "groups": groups,
            "skipped": skipped,
            "grad_norm": grad_norm,
            "learning_rate": optimizer.param_groups[0]["lr"],
            "loss": sum(group["loss"] for group in groups) / len(groups),
            "repetition_rate": sum(g["repetition_rate"] for g in groups) / len(groups),
            "mean_repetition_penalty": sum(g["mean_repetition_penalty"] for g in groups)
            / len(groups),
            **aggregate_ratio_metrics(groups),
            **summarize_advantages([group["advantages"] for group in groups]),
            **diagnostics,
        }
    finally:
        optimizer.zero_grad(set_to_none=True)


def train(
    model: Qwen3Model,
    tokenizer: Tokenizer,
    train_data: list[MathExample],
    config: TrainConfig,
    output_dir: str | Path,
    *,
    eval_data: list[MathExample] | None = None,
    metadata: JsonObject | None = None,
) -> JsonObject:
    """Train an existing model and write metrics, evaluations and weight files.

    output_dir must not exist, so a new run never overwrites previous results.
    No network access or implicit model loading. Pass eval_data when evaluation
    is enabled. Steps count tasks; each update accumulates several task groups.
    """
    config.validate()
    rows = clean_train_data(train_data).examples
    num_tasks = config.steps
    needs_eval = config.eval_before or config.eval_after or config.eval_every > 0
    if needs_eval and not eval_data:
        raise ValueError("Evaluation requested without eval_data")
    if needs_eval:
        clean_train_data(eval_data)
        train_problems = {r["problem"].strip() for r in rows}
        if any(r["problem"].strip() in train_problems for r in eval_data):
            raise ValueError("Train/evaluation problem overlap")
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=False)
    random.seed(config.seed)
    torch.manual_seed(config.seed)
    order_rng = random.Random(config.seed)
    device = next(model.parameters()).device
    report = {
        "status": "running",
        "started_at": datetime.now().astimezone().isoformat(),
        "config": config.to_report(),
        "metadata": metadata or {},
        "environment": {
            "torch": str(torch.__version__),
            "device": str(device),
            "pid": os.getpid(),
            "dtype": str(next(model.parameters()).dtype),
        },
        "memory_monitor": {
            "enabled": config.diagnostics,
            "interval_seconds": 1,
            "ram_limit_gib": 0.0,
        },
        "train_examples": len(rows),
        "eval_examples": len(eval_data or []),
        "planned_steps": num_tasks,
        "algorithm": "clipped_token_grpo_with_format_reward_no_kl_accumulation",
        "update_definition": "one optimizer step over a task batch per inner iteration",
        "accumulation_reduction": "mean over actual batch tasks, including skipped groups as zero",
        "old_policy_refresh": "once per task batch, before all inner iterations",
        "plot_step_definition": "batch_start - 1 + processed_groups_in_batch / inner_epochs",
        "ratio_definition": "token-level current/old before optimizer step; arithmetic mean over measured ratios; skipped groups excluded",
        "ratio_sample_unit": "response_token",
        "loss_reduction": "mean over response tokens, then responses, then tasks",
        "policy_ratio_clipped_definition": "mean(clamp(ratio, 1-clip_eps, 1+clip_eps)); not the effective PPO objective coefficient",
        "clipped_objective_fraction_definition": "fraction with A>0 and ratio>1+eps OR A<0 and ratio<1-eps; all measured ratios in denominator",
        "advantage_definition": "(reward - group_mean) / (group_sample_std + 1e-4)",
        "advantage_statistics_definition": "pooled actual advantages, including skipped groups; reported std uses population variance N; signs use exact zero; no cross-task renormalization",
        "data_order": "full_dataset_shuffle_per_pass" if config.shuffle else "sequential_cyclic",
        "plot": "training.png",
        "prompt_template": render_thinking_prompt("{problem}"),
        "format_reward_parser": "decoded_single_nonempty_block_v2",
        "repetition_detector": "word_8gram_excess_after_two_min64_threshold0.3_v1",
        "reward_definition": "correctness + format_bonus - repetition_penalty_weight * repetition_score",
        "reward_parser": "boxed_only",
        "eos_token_id": tokenizer.eos_token_id,
        "checkpoint_format": "model.state_dict only; no optimizer resume",
        "updates": 0,
        "skipped_updates": 0,
        "completed_steps": 0,
        "completed_batches": 0,
        "processed_groups": 0,
        "skipped_groups": 0,
        "optimizer_history": [],
        "cumulative_train_tokens": 0,
        "cumulative_generated_tokens": 0,
        "train_token_definition": "response targets including EOS, excluding prompt/eval; skipped updates excluded; zero advantages counted if processed",
        "evaluations": [],
        "checkpoints": [],
        "checkpoint_details": {},
        "best_step": None,
        "best_accuracy": None,
    }
    write_json(output_dir / "report.json", report)
    start = time.perf_counter()
    was_training = model.training
    history = []
    verifier = BoundedVerifier(
        output_dir,
        timeout_seconds=config.verifier_timeout_seconds,
        memory_mib=config.verifier_memory_mib,
    )
    monitor = MemoryMonitor(output_dir) if config.diagnostics else None
    try:
        optimizer = torch.optim.AdamW(
            model.parameters(), lr=config.learning_rate, weight_decay=config.weight_decay
        )
        if monitor:
            monitor.record_phase("copy_old_policy")
        old_policy = clone_frozen_policy(model)
        interval = config.eval_every or num_tasks
        full, tail = divmod(num_tasks, interval)
        planned_updates = (
            full * math.ceil(interval / config.gradient_accumulation_steps)
            + math.ceil(tail / config.gradient_accumulation_steps)
        ) * config.inner_epochs
        report["planned_max_updates"] = planned_updates
        report["lr_schedule_updates"] = config.lr_decay_updates

        def evaluate(step: int) -> None:
            if any(e["step"] == step for e in report["evaluations"]):
                return
            print(f"Evaluation: step {step}", flush=True)
            if monitor:
                monitor.record_phase("evaluation", step=step)
            result = evaluate_math500(
                model,
                tokenizer,
                math_data=eval_data,
                max_new_tokens=config.eval_max_new_tokens,
                verifier=verifier,
                prompt_renderer=render_thinking_prompt,
            )
            write_json(output_dir / f"eval_{step:06d}.json", asdict(result))
            report["evaluations"].append(
                {
                    "step": step,
                    "accuracy": result.accuracy,
                    "verification_failures": sum(
                        r.get("verification_status", "ok") != "ok" for r in result.records
                    ),
                    "num_examples": result.num_examples,
                    "cumulative_train_tokens": report["cumulative_train_tokens"],
                    "cumulative_generated_tokens": report["cumulative_generated_tokens"],
                    "elapsed_seconds": result.elapsed_seconds,
                }
            )
            report["verification_failures"] = dict(verifier.failures)
            if report["best_accuracy"] is None or result.accuracy > report["best_accuracy"]:
                checkpoint(step, kind="best", accuracy=result.accuracy)
                report["best_accuracy"] = result.accuracy
                report["best_step"] = step
            write_json(output_dir / "report.json", report)
            if monitor:
                monitor.record_phase("plot")
            render_training_plot(
                output_dir / "training.png",
                history,
                report["evaluations"],
                clip_eps=config.clip_eps,
                update_history=report["optimizer_history"],
                ratio_level="token",
            )

        def checkpoint(step: int, *, kind: str = "last", accuracy: float | None = None) -> None:
            if not config.save_checkpoints:
                return
            path = output_dir / f"model_{kind}.pth"
            if monitor:
                monitor.record_phase("checkpoint", step=step)
            temporary = path.with_suffix(".pth.tmp")
            torch.save(model.state_dict(), temporary)
            temporary.replace(path)
            if path.name not in report["checkpoints"]:
                report["checkpoints"].append(path.name)
            report["checkpoint_details"][kind] = {
                "path": path.name,
                "step": step,
                "accuracy": accuracy,
            }

        if config.eval_before:
            evaluate(0)
        order = list(range(len(rows)))
        with (output_dir / "metrics.jsonl").open("x", encoding="utf-8") as log:
            batch_start = 1
            while batch_start <= num_tasks:
                batch_end = min(num_tasks, batch_start + config.gradient_accumulation_steps - 1)
                # Finish accumulation before evaluating exactly every N tasks.
                if config.eval_every:
                    next_eval = ((batch_start - 1) // config.eval_every + 1) * config.eval_every
                    batch_end = min(batch_end, next_eval)
                batch = []
                for step in range(batch_start, batch_end + 1):
                    position = (step - 1) % len(rows)
                    if position == 0 and config.shuffle:
                        order_rng.shuffle(order)
                    dataset_index = order[position]
                    batch.append(
                        TaskBatchItem(
                            task_step=step, dataset_index=dataset_index, example=rows[dataset_index]
                        )
                    )
                old_policy.load_state_dict(model.state_dict())
                for inner_update in range(1, config.inner_epochs + 1):
                    if monitor:
                        monitor.record_phase(
                            "training",
                            batch_start=batch_start,
                            batch_end=batch_end,
                            inner_epoch=inner_update,
                        )
                    synchronize_device(device)
                    if device.type == "cuda":
                        torch.cuda.reset_peak_memory_stats(device)
                    lr = learning_rate_for_update(config, update=report["updates"] + 1)
                    for param_group in optimizer.param_groups:
                        param_group["lr"] = lr
                    tick = time.perf_counter()
                    update = train_on_task_batch(
                        model,
                        tokenizer,
                        [item.example for item in batch],
                        optimizer=optimizer,
                        config=config,
                        old_policy=old_policy,
                        monitor=monitor,
                        verifier=verifier,
                    )
                    synchronize_device(device)
                    seconds = time.perf_counter() - tick
                    report["updates"] += int(not update["skipped"])
                    report["skipped_updates"] += int(update["skipped"])
                    update_summary = {
                        key: value for key, value in update.items() if key != "groups"
                    }
                    update_summary.update(read_process_memory())
                    update_summary.update(
                        batch_start=batch_start,
                        batch_end=batch_end,
                        inner_epoch=inner_update,
                        plot_step=batch_start - 1 + inner_update * len(batch) / config.inner_epochs,
                        optimizer_steps=report["updates"],
                        seconds=seconds,
                        active_groups=sum(not g["skipped"] for g in update["groups"]),
                    )
                    if device.type == "cuda":
                        update_summary["peak_allocated_gib"] = (
                            torch.cuda.max_memory_allocated(device) / 2**30
                        )
                        update_summary["peak_reserved_gib"] = (
                            torch.cuda.max_memory_reserved(device) / 2**30
                        )
                    report["optimizer_history"].append(update_summary)
                    for offset, (item, metrics) in enumerate(zip(batch, update["groups"])):
                        step, dataset_index, row = item.task_step, item.dataset_index, item.example
                        plot_step = (
                            batch_start
                            - 1
                            + ((inner_update - 1) * len(batch) + offset + 1) / config.inner_epochs
                        )
                        metrics.update(
                            step=step,
                            inner_epoch=inner_update,
                            dataset_index=dataset_index,
                            dataset_pass=(step - 1) // len(rows) + 1,
                            unique_id=row.get("unique_id"),
                            problem=row["problem"],
                            answer=row["answer"],
                            batch_start=batch_start,
                            batch_end=batch_end,
                            batch_size=len(batch),
                            accumulation_index=offset + 1,
                            plot_step=plot_step,
                            update_index=report["updates"] + report["skipped_updates"],
                            optimizer_steps=report["updates"],
                            update_skipped=update["skipped"],
                            update_loss=update["loss"],
                            update_grad_norm=update["grad_norm"],
                            update_seconds=seconds,
                            learning_rate=lr,
                        )
                        record_token_counts(metrics, report)
                        report["processed_groups"] += 1
                        report["skipped_groups"] += int(metrics["skipped"])
                        metrics["stop_reasons"] = dict(
                            Counter(s["stop_reason"] for s in metrics["samples"])
                        )
                        log.write(json.dumps(metrics, ensure_ascii=False, allow_nan=False) + "\n")
                        history.append(
                            {
                                "step": plot_step,
                                "loss": metrics["loss"],
                                "skipped": metrics["skipped"],
                                **{key: metrics[key] for key in RATIO_MEAN_FIELDS},
                                **{key: metrics[key] for key in ADVANTAGE_FIELDS},
                                "ratio_sample_count": metrics["ratio_sample_count"],
                                "cumulative_train_tokens": metrics["cumulative_train_tokens"],
                                "cumulative_generated_tokens": metrics[
                                    "cumulative_generated_tokens"
                                ],
                            }
                        )
                    log.flush()
                    mean_reward = sum(group["mean_reward"] for group in update["groups"]) / len(
                        batch
                    )
                    active_groups = sum(not group["skipped"] for group in update["groups"])
                    print(
                        f"Tasks {batch_start}-{batch_end}/{num_tasks}, inner {inner_update}/{config.inner_epochs}, "
                        f"rollouts={len(batch) * config.num_rollouts}, active_groups={active_groups}/{len(batch)}: "
                        f"reward={mean_reward:.3f}, loss={update['loss']:.4f}, "
                        f"optimizer_steps={report['updates']}, "
                        f"lr={lr:.2g}, grad_norm={update['grad_norm']}, "
                        f"rss={update_summary['rss_gib']:.2f}GiB, "
                        f"train_tokens={report['cumulative_train_tokens']:,}, "
                        f"update_skipped={update['skipped']}, {seconds:.2f}s",
                        flush=True,
                    )
                report["completed_steps"] = batch_end
                report["verification_failures"] = dict(verifier.failures)
                report["completed_batches"] += 1
                # Save before expensive evaluation, including the final step.
                if batch_end == num_tasks or (
                    config.checkpoint_every
                    and batch_end // config.checkpoint_every
                    > (batch_start - 1) // config.checkpoint_every
                ):
                    checkpoint(batch_end)
                write_json(output_dir / "report.json", report)
                if config.eval_every and batch_end % config.eval_every == 0:
                    evaluate(batch_end)
                if batch_end // config.plot_every > (batch_start - 1) // config.plot_every:
                    if monitor:
                        monitor.record_phase("plot")
                    render_training_plot(
                        output_dir / "training.png",
                        history,
                        report["evaluations"],
                        clip_eps=config.clip_eps,
                        update_history=report["optimizer_history"],
                        ratio_level="token",
                    )
                batch_start = batch_end + 1
        if config.eval_after and not any(e["step"] == num_tasks for e in report["evaluations"]):
            evaluate(num_tasks)
        if monitor:
            monitor.record_phase("plot")
        render_training_plot(
            output_dir / "training.png",
            history,
            report["evaluations"],
            clip_eps=config.clip_eps,
            update_history=report["optimizer_history"],
            ratio_level="token",
        )
        report["status"] = "completed"
    except BaseException as exc:
        report["status"] = "interrupted" if isinstance(exc, KeyboardInterrupt) else "failed"
        report["error"] = f"{type(exc).__name__}: {exc}"
        raise
    finally:
        verifier.close()
        report["verification_failures"] = dict(verifier.failures)
        if monitor:
            monitor.close()
        if (output_dir / "memory_limit.json").exists():
            report["status"] = "failed"
            report["error"] = "RAM limit exceeded; see memory_limit.json"
        model.train(was_training)
        model.reset_decode_position()
        report["finished_at"] = datetime.now().astimezone().isoformat()
        report["elapsed_seconds"] = time.perf_counter() - start
        write_json(output_dir / "report.json", report)
    return report


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--weights", type=Path, default=DEFAULT_WEIGHTS_PATH)
    parser.add_argument("--tokenizer", type=Path, default=DEFAULT_TOKENIZER_PATH)
    parser.add_argument("--device", default=None)
    parser.add_argument("--train-data", type=Path, default=ROOT / "assets/math_train.json")
    parser.add_argument("--eval-data", type=Path, default=DEFAULT_DATASET_PATH)
    parser.add_argument("--output-dir", type=Path, default=None)
    defaults = TrainConfig()
    parser.add_argument(
        "--steps",
        type=int,
        default=defaults.steps,
        help="Number of training tasks, not optimizer updates",
    )
    parser.add_argument(
        "--gradient-accumulation-steps",
        type=int,
        default=defaults.gradient_accumulation_steps,
        help="Tasks per optimizer update (default: 5); advantages remain per task",
    )
    parser.add_argument(
        "--eval-every",
        type=int,
        default=defaults.eval_every,
        help="Evaluate every N training tasks (default: 50); 0 disables periodic eval",
    )
    parser.add_argument(
        "--rollout-batch-size",
        type=int,
        default=defaults.rollout_batch_size,
        help="Parallel responses per prompt (1 preserves serial sampler)",
    )
    parser.add_argument(
        "--logprob-batch-size",
        type=int,
        default=defaults.logprob_batch_size,
        help="Physical forward/backward batch of responses; right-padded and masked",
    )
    parser.add_argument(
        "--diagnostics",
        action="store_true",
        help="Measure actual parameter changes; uses extra memory for a weight snapshot",
    )
    parser.add_argument(
        "--verifier-timeout-seconds", type=float, default=defaults.verifier_timeout_seconds
    )
    parser.add_argument(
        "--verifier-memory-mib",
        type=int,
        default=defaults.verifier_memory_mib,
        help="Address-space limit for the separate CPU verifier worker",
    )
    parser.add_argument(
        "--save-checkpoints",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Disable for short diagnostics runs to avoid saving large weight files",
    )
    parser.add_argument("--warmup-updates", type=int, default=defaults.warmup_updates)
    parser.add_argument("--min-lr-ratio", type=float, default=defaults.min_lr_ratio)
    parser.add_argument(
        "--lr-decay-updates",
        type=int,
        default=defaults.lr_decay_updates,
        help="Cosine horizon in actual optimizer updates, including warmup; then hold minimum LR",
    )
    parser.add_argument(
        "--repetition-penalty-weight",
        type=float,
        default=defaults.repetition_penalty_weight,
        help="Subtract weight * repetition score from reward (default: 0, disabled)",
    )
    parser.add_argument(
        "--plot-every",
        type=int,
        default=defaults.plot_every,
        help="Refresh PNG after every N tasks at batch boundaries, also after eval and at completion",
    )
    for name in (
        "num_rollouts",
        "max_new_tokens",
        "seed",
        "inner_epochs",
        "eval_max_new_tokens",
        "checkpoint_every",
    ):
        parser.add_argument(
            "--" + name.replace("_", "-"), type=int, default=getattr(defaults, name)
        )
    for name in (
        "temperature",
        "top_p",
        "learning_rate",
        "weight_decay",
        "max_grad_norm",
        "clip_eps",
        "format_reward_weight",
    ):
        parser.add_argument(
            "--" + name.replace("_", "-"), type=float, default=getattr(defaults, name)
        )
    for name in ("shuffle", "eval_before"):
        parser.add_argument("--" + name.replace("_", "-"), action="store_true")
    parser.add_argument(
        "--eval-after", action=argparse.BooleanOptionalAction, default=defaults.eval_after
    )
    return parser


def main() -> None:
    parser = build_parser()
    args = parser.parse_args()
    config = TrainConfig(**{key: getattr(args, key) for key in TrainConfig.__dataclass_fields__})
    try:
        config.validate()
        prepared = clean_train_data(load_math_examples(args.train_data))
        rows, skipped = prepared.examples, prepared.skipped_answer_ids
        eval_data = None
        if config.eval_before or config.eval_after or config.eval_every:
            eval_data = load_math_examples(args.eval_data)
    except ValueError as exc:
        parser.error(str(exc))
    tokenizer = Qwen3Tokenizer(tokenizer_file_path=args.tokenizer)
    model = load_model(weights_path=args.weights, device=args.device)
    output = args.output_dir or ROOT / "reports" / datetime.now().astimezone().strftime(
        "train_rl_exp_%Y-%m-%d_%H-%M-%S_%f%z"
    )
    print(
        f"Device: {next(model.parameters()).device}; train: {len(rows)}; skipped empty answers: {len(skipped)}"
    )
    print(f"Run directory: {output}")
    metadata = {
        key: str(value) if isinstance(value, Path) else value for key, value in vars(args).items()
    }
    metadata.update(config.to_report(), chat_template=False, empty_answers="skip", eval_limit=None)
    metadata["skipped_empty_answer_ids"] = skipped
    train(
        model,
        tokenizer,
        train_data=rows,
        config=config,
        output_dir=output,
        eval_data=eval_data,
        metadata=metadata,
    )
    print(f"Report: {output / 'report.json'}")


if __name__ == "__main__":
    main()
