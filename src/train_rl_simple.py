# Copyright (c) Sebastian Raschka
# SPDX-License-Identifier: Apache-2.0
# Adapted from ch06.py (simplified policy-gradient algorithm) at:
# https://github.com/rasbt/reasoning-from-scratch/tree/
# a788466dc85cfe8617b6c0b809ed4ab9084485de
# License: ../licenses/reasoning-from-scratch-LICENSE

r"""Упрощённое RLVR из главы 6: sequence-level REINFORCE.

Одна задача → G ответов текущей модели → строгая boxed-награда 0/1.
A_i = (r_i - mean(r)) / (sample_std(r) + 1e-4), advantages detached.
Для каждого ответа повторяем forward с градиентами:
L_i = -A_i * sum_t log pi(y_it | prompt, y_i,<t).
Backward по одному ответу с делением на G; затем clipping градиента и AdamW.
Промпт исключён из loss, сгенерированный EOS включён.
Группа с нулевыми advantages пропускает backward и optimizer step.
Нет old/ref policy, KL, ratio clipping или thinking-бонуса.

Это режим reference_simple. Base tokenizer не применяет chat template.
Sampling использует temperature/top-p; loss — исходные logprobs модели.
--steps считает задачи; eval/checkpoint по умолчанию каждые 5 задач.
Сохраняются только model_last.pth и model_best.pth, без optimizer state.
При равенстве accuracy сохраняется более ранний best; baseline тоже участвует.

uv run python -m src.train_rl_simple --steps 100 --eval-before
"""

from __future__ import annotations

import argparse
from collections import Counter
from dataclasses import asdict, dataclass
from datetime import datetime
import json
import math
from pathlib import Path
import random
import time

import torch

if __package__:
    from .qwen3_06b import DEFAULT_WEIGHTS_PATH, Qwen3Model, load_model, synchronize_device
    from .tokenizer import Qwen3Tokenizer, DEFAULT_TOKENIZER_PATH
    from .verify_math_500 import (
        DEFAULT_DATASET_PATH,
        evaluate_math500,
        load_math_examples,
        render_prompt,
        verify_response,
    )
else:
    from qwen3_06b import DEFAULT_WEIGHTS_PATH, Qwen3Model, load_model, synchronize_device
    from tokenizer import Qwen3Tokenizer, DEFAULT_TOKENIZER_PATH
    from verify_math_500 import (
        DEFAULT_DATASET_PATH,
        evaluate_math500,
        load_math_examples,
        render_prompt,
        verify_response,
    )

if __package__:
    from .rl_common import (
        GroupMetrics,
        sample_response,
        sequence_logprob,
        group_advantages,
        clean_train_data,
        write_json,
        record_token_counts,
    )
    from .rl_plots import render_basic_training_plot as render_training_plot
    from .math_types import MathExample, Tokenizer, JsonObject
else:
    from rl_common import (
        GroupMetrics,
        sample_response,
        sequence_logprob,
        group_advantages,
        clean_train_data,
        write_json,
        record_token_counts,
    )
    from rl_plots import render_basic_training_plot as render_training_plot
    from math_types import MathExample, Tokenizer, JsonObject

ROOT = Path(__file__).resolve().parents[1]


@dataclass(frozen=True)
class TrainConfig:
    steps: int = 50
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
    eval_every: int = 5
    eval_before: bool = False
    eval_after: bool = True
    eval_max_new_tokens: int = 2048
    checkpoint_every: int = 5

    def to_report(self) -> JsonObject:
        return {**asdict(self), "skip_zero_advantage_updates": True}

    def validate(self) -> None:
        for name in ("steps", "num_rollouts", "max_new_tokens", "eval_max_new_tokens"):
            if getattr(self, name) < 1:
                raise ValueError(f"{name} must be positive")
        if self.plot_every < 1:
            raise ValueError("plot_every must be positive")
        if self.num_rollouts < 2:
            raise ValueError("num_rollouts must be >= 2 (sample standard deviation)")
        for name in ("temperature", "learning_rate", "max_grad_norm"):
            if not math.isfinite(getattr(self, name)) or getattr(self, name) <= 0:
                raise ValueError(f"{name} must be finite and positive")
        for name in ("weight_decay",):
            if not math.isfinite(getattr(self, name)) or getattr(self, name) < 0:
                raise ValueError(f"{name} must be finite and nonnegative")
        if not 0 < self.top_p <= 1:
            raise ValueError("top_p must be in (0, 1]")
        if self.eval_every < 0 or self.checkpoint_every < 0:
            raise ValueError("eval_every and checkpoint_every must be nonnegative")


def policy_loss(
    logp: torch.Tensor,  # [], response sequence logprob
    advantage: torch.Tensor,  # [], this response's group-relative advantage
) -> torch.Tensor:  # []
    """One response's weighted cross-entropy; average over G in the caller."""
    return -advantage.detach() * logp


def train_on_task(
    model: Qwen3Model,
    tokenizer: Tokenizer,
    example: MathExample,
    optimizer: torch.optim.Optimizer,
    config: TrainConfig,
) -> GroupMetrics:
    """One sampled group and optimizer update; caller owns all models.

    Gradients accumulate across independent sequences before one AdamW step.
    Sampling and likelihood use eval mode to avoid dropout distribution shifts.
    The model's original training mode is restored even on failure.
    """
    config.validate()
    prompt = render_prompt(example["problem"])
    # Validate the reference before generating potentially expensive rollouts.
    verify_response("", expected_answer=example["answer"], require_boxed=True)
    device = next(model.parameters()).device
    was_training = model.training
    model.eval()
    optimizer.zero_grad(set_to_none=True)
    try:
        samples, rewards = [], []
        rollouts = []
        for _ in range(config.num_rollouts):
            roll = sample_response(
                model,
                tokenizer,
                prompt,
                max_new_tokens=config.max_new_tokens,
                temperature=config.temperature,
                top_p=config.top_p,
            )
            rollouts.append(roll)
            verification = verify_response(
                roll.response_text, expected_answer=example["answer"], require_boxed=True
            )
            response_ids = roll.token_ids[roll.prompt_length :].tolist()
            reward = verification.reward
            rewards.append(reward)
            samples.append(
                {
                    "text": roll.response_text,
                    "token_ids": response_ids,
                    "extracted": verification.extracted,
                    "correctness_reward": verification.reward,
                    "reward": reward,
                    "generated_tokens": len(response_ids),
                    "stop_reason": roll.stop_reason,
                }
            )
        advantages = group_advantages(torch.tensor(rewards, device=device))  # [GROUP]
        zero_adv = bool((advantages == 0).all())
        skipped = zero_adv
        loss_total = 0.0
        grad_norm = None
        if not skipped:
            for roll, adv in zip(rollouts, advantages):
                logp = sequence_logprob(model, roll.token_ids, prompt_length=roll.prompt_length)
                loss = policy_loss(logp, advantage=adv) / config.num_rollouts
                if not torch.isfinite(loss):
                    raise FloatingPointError("Non-finite loss; weights were not updated")
                loss.backward()
                loss_total += loss.detach().item()
            grad_norm = float(
                torch.nn.utils.clip_grad_norm_(
                    model.parameters(), max_norm=config.max_grad_norm, error_if_nonfinite=True
                )
            )
            optimizer.step()
        return {
            "loss": loss_total,
            "grad_norm": grad_norm,
            "rewards": rewards,
            "mean_reward": sum(rewards) / len(rewards),
            "advantages": advantages.tolist(),
            "zero_advantage": zero_adv,
            "skipped": skipped,
            "samples": samples,
        }
    finally:
        optimizer.zero_grad(set_to_none=True)
        model.reset_decode_position()
        model.train(was_training)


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
    is enabled. Each step consumes the next problem in the full training set.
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
            "dtype": str(next(model.parameters()).dtype),
        },
        "train_examples": len(rows),
        "eval_examples": len(eval_data or []),
        "planned_steps": num_tasks,
        "algorithm": "group_normalized_reinforce",
        "data_order": "full_dataset_shuffle_per_pass" if config.shuffle else "sequential_cyclic",
        "plot": "training.png",
        "prompt_template": render_prompt("{problem}"),
        "reward_parser": "boxed_only",
        "eos_token_id": tokenizer.eos_token_id,
        "checkpoint_format": "model.state_dict only; no optimizer resume",
        "updates": 0,
        "skipped_updates": 0,
        "completed_steps": 0,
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
    try:
        optimizer = torch.optim.AdamW(
            model.parameters(), lr=config.learning_rate, weight_decay=config.weight_decay
        )

        def evaluate(step: int) -> None:
            if any(e["step"] == step for e in report["evaluations"]):
                return
            print(f"Evaluation: step {step}", flush=True)
            result = evaluate_math500(
                model, tokenizer, math_data=eval_data, max_new_tokens=config.eval_max_new_tokens
            )
            write_json(output_dir / f"eval_{step:06d}.json", asdict(result))
            report["evaluations"].append(
                {
                    "step": step,
                    "accuracy": result.accuracy,
                    "num_examples": result.num_examples,
                    "cumulative_train_tokens": report["cumulative_train_tokens"],
                    "cumulative_generated_tokens": report["cumulative_generated_tokens"],
                    "elapsed_seconds": result.elapsed_seconds,
                }
            )
            if report["best_accuracy"] is None or result.accuracy > report["best_accuracy"]:
                checkpoint(step, kind="best", accuracy=result.accuracy)
                report["best_accuracy"] = result.accuracy
                report["best_step"] = step
            write_json(output_dir / "report.json", report)
            render_training_plot(output_dir / "training.png", history, report["evaluations"])

        def checkpoint(step: int, *, kind: str = "last", accuracy: float | None = None) -> None:
            path = output_dir / f"model_{kind}.pth"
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
            for step in range(1, num_tasks + 1):
                position = (step - 1) % len(rows)
                if position == 0 and config.shuffle:
                    order_rng.shuffle(order)
                row = rows[order[position]]
                synchronize_device(device)
                tick = time.perf_counter()
                metrics = train_on_task(model, tokenizer, row, optimizer=optimizer, config=config)
                synchronize_device(device)
                metrics.update(
                    step=step,
                    dataset_index=order[position],
                    dataset_pass=(step - 1) // len(rows) + 1,
                    unique_id=row.get("unique_id"),
                    problem=row["problem"],
                    answer=row["answer"],
                    seconds=time.perf_counter() - tick,
                )
                record_token_counts(metrics, report)
                metrics["stop_reasons"] = dict(
                    Counter(s["stop_reason"] for s in metrics["samples"])
                )
                log.write(json.dumps(metrics, ensure_ascii=False, allow_nan=False) + "\n")
                log.flush()
                history.append(
                    {
                        key: metrics[key]
                        for key in (
                            "step",
                            "loss",
                            "skipped",
                            "cumulative_train_tokens",
                            "cumulative_generated_tokens",
                        )
                    }
                )
                report["updates"] += int(not metrics["skipped"])
                report["skipped_updates"] += int(metrics["skipped"])
                print(
                    f"Step {step}/{num_tasks}, rollouts={config.num_rollouts}: "
                    f"reward={metrics['mean_reward']:.3f}, loss={metrics['loss']:.4f}, "
                    f"train_tokens={metrics['cumulative_train_tokens']:,}, "
                    f"skipped={metrics['skipped']}, {metrics['seconds']:.2f}s",
                    flush=True,
                )
                report["completed_steps"] = step
                # Save before expensive evaluation, including the final step.
                if step == num_tasks or (
                    config.checkpoint_every and step % config.checkpoint_every == 0
                ):
                    checkpoint(step)
                write_json(output_dir / "report.json", report)
                if config.eval_every and step % config.eval_every == 0:
                    evaluate(step)
                if step % config.plot_every == 0:
                    render_training_plot(
                        output_dir / "training.png", history, report["evaluations"]
                    )
        if config.eval_after and not any(e["step"] == num_tasks for e in report["evaluations"]):
            evaluate(num_tasks)
        render_training_plot(output_dir / "training.png", history, report["evaluations"])
        report["status"] = "completed"
    except BaseException as exc:
        report["status"] = "interrupted" if isinstance(exc, KeyboardInterrupt) else "failed"
        report["error"] = f"{type(exc).__name__}: {exc}"
        raise
    finally:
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
        help="Number of tasks/optimizer steps; each generates num_rollouts answers",
    )
    parser.add_argument(
        "--plot-every",
        type=int,
        default=defaults.plot_every,
        help="Refresh PNG every N outer steps, also after eval and at completion",
    )
    for name in (
        "num_rollouts",
        "max_new_tokens",
        "seed",
        "eval_every",
        "eval_max_new_tokens",
        "checkpoint_every",
    ):
        parser.add_argument(
            "--" + name.replace("_", "-"), type=int, default=getattr(defaults, name)
        )
    for name in ("temperature", "top_p", "learning_rate", "weight_decay", "max_grad_norm"):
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
        "train_rl_simple_%Y-%m-%d_%H-%M-%S_%f%z"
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
