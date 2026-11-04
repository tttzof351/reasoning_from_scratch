"""Accumulation over tasks, old-policy lifetime and task-based eval scheduling."""

import copy
from dataclasses import replace
import json
import math
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import torch

from helpers import tiny_model, TinyTokenizer, rollouts
from src import train_rl_exp as exp
from src.verify_math_500 import EvaluationResult
from src.rl_common import Rollout, sequence_logprob


class AccumulationTests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(42)
        self.model = tiny_model()
        self.tok = TinyTokenizer()
        self.row = {"problem": "1+1?", "answer": "2"}
        self.cfg = exp.TrainConfig(num_rollouts=2, clip_eps=0.2, eval_every=0, eval_after=False)

    def test_repetition_score_ignores_short_text_and_two_copies(self):
        self.assertEqual(exp.repetition_score(""), 0.0)
        self.assertEqual(exp.repetition_score("repeat " * 63), 0.0)
        paragraph = " ".join(f"word{i}" for i in range(80))
        self.assertEqual(exp.repetition_score(paragraph), 0.0)
        self.assertEqual(exp.repetition_score(f"{paragraph}\n{paragraph}"), 0.0)
        self.assertGreater(exp.repetition_score((paragraph + "\n") * 5), 0.0)
        loop = "_ B " * 100
        self.assertTrue(0.9 < exp.repetition_score(loop) <= 1.0)
        self.assertEqual(
            exp.repetition_score(loop), exp.repetition_score(loop.replace(" ", "\n\t"))
        )

    def test_repetition_penalty_preserves_correctness_and_conditional_format(self):
        looping_text = "<think>" + "_ B " * 100 + r"</think>\boxed{2}"
        samples = [replace(rollouts()[0], response_text=looping_text), rollouts()[1]]
        for weight in (0.0, 0.2):
            with self.subTest(weight=weight):
                cfg = replace(
                    self.cfg,
                    repetition_penalty_weight=weight,
                )
                with patch.object(exp, "sample_response", side_effect=samples):
                    result = exp.train_on_task_batch(
                        self.model,
                        self.tok,
                        [self.row],
                        optimizer=torch.optim.SGD(self.model.parameters(), lr=0.01),
                        config=cfg,
                        old_policy=exp.clone_frozen_policy(self.model),
                    )
                s = result["groups"][0]["samples"][0]
                self.assertEqual(s["correctness_reward"], 1.0)
                self.assertEqual(s["format_bonus"], 1.0)
                self.assertAlmostEqual(
                    s["repetition_penalty"], weight * exp.repetition_score(looping_text)
                )
                self.assertAlmostEqual(s["reward"], 2.0 - s["repetition_penalty"])
                self.assertEqual(result["repetition_rate"], 0.5)
                self.assertAlmostEqual(
                    result["mean_repetition_penalty"], s["repetition_penalty"] / 2
                )

    def test_repetition_penalty_gives_signal_to_all_wrong_group(self):
        looping_text = "<think>" + "_ B " * 100 + r"</think>\boxed{3}"
        samples = [replace(rollouts()[0], response_text=looping_text), rollouts()[1]]
        for weight in (0.0, 0.2):
            with self.subTest(weight=weight):
                cfg = replace(
                    self.cfg,
                    repetition_penalty_weight=weight,
                )
                with patch.object(exp, "sample_response", side_effect=samples):
                    result = exp.train_on_task_batch(
                        self.model,
                        self.tok,
                        [self.row],
                        optimizer=torch.optim.SGD(self.model.parameters(), lr=0.01),
                        config=cfg,
                        old_policy=exp.clone_frozen_policy(self.model),
                    )
                group = result["groups"][0]
                self.assertTrue(
                    all(s["correctness_reward"] == s["format_bonus"] == 0 for s in group["samples"])
                )
                self.assertEqual(result["skipped"], weight == 0)
                if weight:
                    self.assertLess(group["rewards"][0], 0)
                    self.assertEqual(group["rewards"][1], 0)
                    self.assertLess(group["advantages"][0], 0)
                    self.assertGreater(group["advantages"][1], 0)
                    self.assertTrue(math.isfinite(result["grad_norm"]) and result["grad_norm"] > 0)
                else:
                    self.assertEqual(group["rewards"], [0.0, 0.0])

    def test_repetition_penalty_cli_and_validation(self):
        self.assertEqual(exp.build_parser().parse_args([]).repetition_penalty_weight, 0.0)
        args = exp.build_parser().parse_args(["--repetition-penalty-weight", "0.2"])
        self.assertEqual(args.repetition_penalty_weight, 0.2)
        for weight in (-0.1, float("nan"), float("inf")):
            with self.assertRaises(ValueError):
                replace(self.cfg, repetition_penalty_weight=weight).validate()

    def test_padded_logprobs_and_gradients_match_serial(self):
        samples = rollouts() + [
            Rollout(
                token_ids=torch.tensor([2, 1, 4, 6, 3, 15]),
                prompt_length=3,
                response_text=r"\boxed{2}",
                stop_reason="eos",
            )
        ]
        other = copy.deepcopy(self.model)
        actual = exp.response_token_logprobs(self.model, samples).values.sum(dim=1)
        expected = torch.stack(
            [sequence_logprob(other, r.token_ids, prompt_length=r.prompt_length) for r in samples]
        )
        torch.testing.assert_close(actual, expected, rtol=1e-5, atol=1e-6)
        weights = torch.tensor([0.3, -0.2, 0.7])
        (actual * weights).sum().backward()
        (expected * weights).sum().backward()
        for p, q in zip(self.model.parameters(), other.parameters()):
            torch.testing.assert_close(p.grad, q.grad, rtol=1e-4, atol=2e-6)

    def test_batched_sampling_masks_finished_rows(self):
        # First row stops immediately, second ends after three tokens.
        with patch(
            "torch.multinomial",
            side_effect=[
                torch.tensor([[15], [3]]),
                torch.tensor([[4], [6]]),
                torch.tensor([[7], [15]]),
            ],
        ):
            result = exp.sample_responses(
                self.model, self.tok, "x", count=2, max_new_tokens=5, temperature=0.8, top_p=0.9
            )
        self.assertEqual(result[0].token_ids.tolist(), [1, 2, 15])
        self.assertEqual(result[1].token_ids.tolist(), [1, 2, 3, 6, 15])
        self.assertEqual([r.stop_reason for r in result], ["eos", "eos"])
        self.assertEqual(self.model.current_pos, 0)
        self.assertTrue(self.model.training)
        with patch("torch.multinomial", return_value=torch.tensor([[3], [4]])):
            result = exp.sample_responses(
                self.model, self.tok, "x", count=2, max_new_tokens=2, temperature=0.8, top_p=0.9
            )
        self.assertEqual([r.stop_reason for r in result], ["max_new_tokens"] * 2)
        self.assertEqual([r.token_ids.numel() for r in result], [4, 4])

    def test_token_logprobs_mask_prompt_padding_and_include_eos(self):
        samples = rollouts() + [
            Rollout(
                token_ids=torch.tensor([2, 1, 4, 6, 3, 15]),
                prompt_length=3,
                response_text="",
                stop_reason="eos",
            )
        ]
        result = exp.response_token_logprobs(self.model, samples)
        logps, mask = result.values, result.response_mask
        self.assertEqual(mask.sum(dim=1).tolist(), [6, 2, 3])
        for i, sample in enumerate(samples):
            logits = self.model(sample.token_ids[:-1].unsqueeze(0))[0].float()
            expected = logits.log_softmax(-1).gather(1, sample.token_ids[1:, None]).squeeze(1)
            torch.testing.assert_close(logps[i][mask[i]], expected[sample.prompt_length - 1 :])
        self.assertTrue((logps[~mask] == 0).all())

    def test_token_clipping_gradients_detach_and_mask(self):
        current = torch.tensor([[2.0, 0.5, 1.0], [0.5, 2.0, 1.0]]).log().requires_grad_()
        old = torch.zeros_like(current, requires_grad=True)
        adv = torch.tensor([1.0, -1.0], requires_grad=True)
        mask = torch.tensor([[True, True, False], [True, True, False]])
        losses, ratios = exp.clipped_token_loss(
            logprobs=current, advantages=adv, old_logprobs=old, clip_eps=0.2, response_mask=mask
        )
        torch.testing.assert_close(losses, torch.tensor([-0.85, 1.4]))
        losses.mean().backward()
        torch.testing.assert_close(
            current.grad, torch.tensor([[0.0, -0.125, 0.0], [0.0, 0.5, 0.0]])
        )
        self.assertIsNone(old.grad)
        self.assertIsNone(adv.grad)
        metrics = exp.summarize_ratios(
            ratios.detach()[mask].tolist(),
            adv.detach()[:, None].expand_as(ratios)[mask].tolist(),
            clip_eps=0.2,
        )
        self.assertEqual(metrics["ratio_sample_count"], 4)
        self.assertEqual(metrics["clipped_objective_fraction"], 0.5)

    def test_token_accumulation_matches_serial_objective_with_skips(self):
        for physical_batch in (1, 2):
            with self.subTest(physical_batch=physical_batch):
                actual, expected = copy.deepcopy(self.model), copy.deepcopy(self.model)
                old = exp.clone_frozen_policy(self.model)
                # Two tasks, one with no reward variation. Unequal response lengths.
                groups = [rollouts(), [rollouts()[0]] * 2]
                advantages = [
                    exp.group_advantages(torch.tensor([2.0, 0.0])),
                    torch.zeros(2),
                ]
                objective = 0
                for group, advs in zip(groups, advantages):
                    for sample, adv in zip(group, advs):
                        logits = expected(sample.token_ids[:-1].unsqueeze(0))[0].float()
                        target_logps = (
                            logits.log_softmax(-1).gather(1, sample.token_ids[1:, None]).squeeze(1)
                        )
                        # At current == old, the ratio gradient matches weighted logprobs.
                        response_logps = target_logps[sample.prompt_length - 1 :]
                        denominator = response_logps.numel()
                        objective = objective - adv * response_logps.sum() / denominator / 4
                objective.backward()
                expected_norm = float(
                    torch.nn.utils.clip_grad_norm_(expected.parameters(), max_norm=1.0)
                )
                torch.optim.SGD(expected.parameters(), lr=0.01).step()
                cfg = replace(
                    self.cfg,
                    logprob_batch_size=physical_batch,
                )
                with patch.object(exp, "sample_response", side_effect=sum(groups, [])):
                    result = exp.train_on_task_batch(
                        actual,
                        self.tok,
                        [self.row] * 2,
                        optimizer=torch.optim.SGD(actual.parameters(), lr=0.01),
                        config=cfg,
                        old_policy=old,
                    )
                self.assertAlmostEqual(result["grad_norm"], expected_norm, places=5)
                self.assertEqual(result["ratio_sample_count"], 8)
                self.assertEqual(result["advantage_sample_count"], 4)
                self.assertAlmostEqual(result["policy_ratio"], 1.0)
                self.assertEqual(result["groups"][1]["ratio_sample_count"], 0)
                for p, q in zip(actual.parameters(), expected.parameters()):
                    torch.testing.assert_close(p, q, rtol=1e-5, atol=1e-6)
                self.assertTrue(all(p.grad is None for p in old.parameters()))

    def test_cosine_custom_horizon_reaches_floor_and_holds(self):
        cfg = replace(
            self.cfg, learning_rate=3e-6, warmup_updates=20, lr_decay_updates=1200, min_lr_ratio=0.1
        )
        cfg.validate()
        rates = [exp.learning_rate_for_update(cfg, update=i) for i in (1, 20, 21, 600, 1200, 4800)]
        self.assertAlmostEqual(rates[0], 1.5e-7)
        self.assertEqual(rates[1:3], [3e-6, 3e-6])
        self.assertTrue(3e-7 < rates[3] < 3e-6)
        self.assertAlmostEqual(rates[4], 3e-7)
        self.assertEqual(rates[4], rates[5])
        with self.assertRaises(ValueError):
            replace(cfg, lr_decay_updates=20).validate()

    def test_token_training_report_and_plot_with_sixteen_rollouts(self):
        cfg = replace(
            self.cfg,
            steps=7,
            num_rollouts=16,
            rollout_batch_size=8,
            logprob_batch_size=2,
            learning_rate=0.001,
            warmup_updates=1,
            lr_decay_updates=4,
            save_checkpoints=False,
            diagnostics=True,
        )

        def sample(*args, count, **kwargs):
            return rollouts() * (count // 2)

        with tempfile.TemporaryDirectory() as directory:
            dest = Path(directory) / "run"
            with patch.object(exp, "sample_responses", side_effect=sample):
                report = exp.train(
                    self.model, self.tok, train_data=[self.row], config=cfg, output_dir=dest
                )
            saved = json.loads((dest / "report.json").read_text())
            self.assertEqual(saved["ratio_sample_unit"], "response_token")
            self.assertEqual(saved["config"]["loss_normalization"], "response")
            self.assertEqual(saved["config"]["advantage_normalization"], "std")
            self.assertEqual(
                saved["advantage_definition"], "(reward - group_mean) / (group_sample_std + 1e-4)"
            )
            self.assertEqual(
                saved["loss_reduction"], "mean over response tokens, then responses, then tasks"
            )
            self.assertIn("token", saved["algorithm"])
            self.assertEqual(saved["lr_schedule_updates"], 4)
            self.assertTrue((dest / "training.png").exists())
            records = [
                json.loads(line) for line in (dest / "metrics.jsonl").read_text().splitlines()
            ]
        self.assertEqual(report["updates"], 4)
        self.assertEqual(report["cumulative_train_tokens"], 7 * 2 * 64)
        self.assertTrue(all(r["ratio_sample_count"] == 64 for r in records))
        self.assertTrue(all(r["advantage_sample_count"] == 16 for r in records))
        updates = report["optimizer_history"]
        self.assertAlmostEqual(updates[0]["policy_ratio"], 1.0)
        self.assertNotAlmostEqual(updates[1]["policy_ratio"], 1.0, places=6)
        self.assertAlmostEqual(updates[-1]["learning_rate"], 0.0001)
        self.assertTrue(all(math.isfinite(u["grad_norm"]) and u["grad_norm"] > 0 for u in updates))

    def test_physical_batch_update_matches_serial(self):
        other = copy.deepcopy(self.model)
        old = exp.clone_frozen_policy(self.model)
        for model, batch_size in ((self.model, 1), (other, 2)):
            with patch.object(exp, "sample_response", side_effect=rollouts() * 2):
                exp.train_on_task_batch(
                    model,
                    self.tok,
                    [self.row] * 2,
                    optimizer=torch.optim.SGD(model.parameters(), lr=0.01),
                    config=replace(self.cfg, logprob_batch_size=batch_size),
                    old_policy=old,
                )
        for p, q in zip(self.model.parameters(), other.parameters()):
            torch.testing.assert_close(p, q, rtol=1e-5, atol=1e-6)

    def test_lr_warmup_cosine_and_parameter_diagnostics(self):
        cfg = replace(
            self.cfg,
            learning_rate=0.01,
            warmup_updates=2,
            min_lr_ratio=0.1,
            lr_decay_updates=6,
            diagnostics=True,
        )
        rates = [exp.learning_rate_for_update(cfg, update=i) for i in range(1, 7)]
        self.assertEqual(rates[:3], [0.005, 0.01, 0.01])
        self.assertAlmostEqual(rates[-1], 0.001)
        self.assertTrue(all(a >= b for a, b in zip(rates[2:], rates[3:])))
        with patch.object(exp, "sample_response", side_effect=rollouts()):
            result = exp.train_on_task_batch(
                self.model,
                self.tok,
                [self.row],
                optimizer=torch.optim.AdamW(self.model.parameters(), lr=0.01),
                config=cfg,
                old_policy=exp.clone_frozen_policy(self.model),
            )
        self.assertGreater(result["relative_parameter_change"], 0)
        self.assertGreater(result["changed_parameter_fraction"], 0)
        self.assertFalse(result["zero_gradient"])

    def test_skip_does_not_advance_warmup_and_can_disable_checkpoint(self):
        cfg = replace(
            self.cfg,
            steps=2,
            inner_epochs=1,
            gradient_accumulation_steps=1,
            warmup_updates=2,
            learning_rate=0.01,
            save_checkpoints=False,
        )
        with tempfile.TemporaryDirectory() as directory:
            dest = Path(directory) / "run"
            with (
                patch.object(exp, "sample_response", side_effect=[rollouts()[0]] * 2 + rollouts()),
                patch.object(exp, "render_training_plot"),
            ):
                report = exp.train(
                    self.model, self.tok, train_data=[self.row], config=cfg, output_dir=dest
                )
            self.assertEqual(report["updates"], 1)
            self.assertEqual(report["skipped_updates"], 1)
            self.assertEqual(
                [u["learning_rate"] for u in report["optimizer_history"]], [0.005, 0.005]
            )
            self.assertEqual(list(dest.glob("*.pth")), [])

    def test_ratio_means_and_sign_dependent_clipping(self):
        ratios = [0.5, 2.0]
        # Both ratios are outside, but neither term uses the clipped branch.
        metrics = exp.summarize_ratios(ratios, [1.0, -1.0], clip_eps=0.2)
        self.assertEqual(metrics["policy_ratio"], 1.25)
        self.assertEqual(metrics["policy_ratio_clipped"], 1.0)  # Not clamp(1.25) = 1.2.
        self.assertEqual(metrics["ratio_outside_clip_fraction"], 1.0)
        self.assertEqual(metrics["clipped_objective_fraction"], 0.0)
        self.assertEqual(
            exp.summarize_ratios(ratios, [-1.0, 1.0], clip_eps=0.2)["clipped_objective_fraction"],
            1.0,
        )
        self.assertEqual(
            exp.summarize_ratios(ratios, [0.0, 0.0], clip_eps=0.2)["clipped_objective_fraction"],
            0.0,
        )

        missing = exp.summarize_ratios([], [], clip_eps=0.2)
        combined = exp.aggregate_ratio_metrics(
            [metrics, missing, exp.summarize_ratios([1.0], [1.0], clip_eps=0.2)]
        )
        self.assertEqual(combined["ratio_sample_count"], 3)
        self.assertAlmostEqual(combined["policy_ratio"], 3.5 / 3)
        self.assertEqual(combined["policy_ratio_clipped"], 1.0)
        self.assertAlmostEqual(combined["ratio_outside_clip_fraction"], 2 / 3)
        self.assertIsNone(exp.aggregate_ratio_metrics([missing])["policy_ratio"])

    def test_advantage_statistics_pool_values_and_include_zero_groups(self):
        stats = exp.summarize_advantages([[1.0, -1.0], [0.0, 0.0, 0.0, 0.0]])
        self.assertEqual(stats["advantage_mean"], 0.0)
        self.assertAlmostEqual(stats["advantage_std"], math.sqrt(1 / 3))
        self.assertAlmostEqual(stats["advantage_mean_abs"], 1 / 3)
        self.assertEqual(stats["advantage_min"], -1.0)
        self.assertEqual(stats["advantage_max"], 1.0)
        self.assertEqual(stats["advantage_positive_fraction"], 1 / 6)
        self.assertEqual(stats["advantage_negative_fraction"], 1 / 6)
        self.assertEqual(stats["advantage_zero_fraction"], 4 / 6)
        self.assertEqual(stats["zero_advantage_group_fraction"], 0.5)
        self.assertEqual(stats["advantage_sample_count"], 6)
        self.assertEqual(stats["advantage_group_count"], 2)
        self.assertIsNone(exp.summarize_advantages([])["advantage_mean"])
        zeros = exp.summarize_advantages([[0.0, 0.0]])
        self.assertEqual(zeros["advantage_std"], 0.0)
        self.assertEqual(zeros["zero_advantage_group_fraction"], 1.0)

    def test_ratio_gaps_and_measured_zero_advantages_in_plot(self):
        from matplotlib.figure import Figure
        from PIL import Image

        captured = {}
        original = Figure.savefig

        def save(figure, *args, **kwargs):
            captured["axes"] = len(figure.axes)
            axis = figure.axes[2]
            captured["scale"] = axis.get_yscale()
            captured["ratios"] = {line.get_label(): list(line.get_ydata()) for line in axis.lines}
            captured["advantages"] = {
                line.get_label(): list(line.get_ydata()) for line in figure.axes[4].lines
            }
            captured["signs"] = {
                line.get_label(): list(line.get_ydata()) for line in figure.axes[5].lines
            }
            return original(figure, *args, **kwargs)

        history = []
        for i, ratios in enumerate(([0.5, 2.0], [], [1.0, 1.0])):
            history.append(
                {
                    "step": i + 1,
                    "loss": 0.0,
                    "skipped": not ratios,
                    "cumulative_train_tokens": i * 8,
                    "cumulative_generated_tokens": (i + 1) * 8,
                    **exp.summarize_ratios(ratios, [1.0, -1.0], clip_eps=0.2),
                }
            )
        updates = [
            {"plot_step": i + 1, **exp.summarize_advantages([group])}
            for i, group in enumerate(([1.0, -1.0], [0.0, 0.0], [1.0, -1.0]))
        ]
        with (
            tempfile.TemporaryDirectory() as directory,
            patch.object(Figure, "savefig", autospec=True, side_effect=save),
        ):
            path = Path(directory) / "training.png"
            exp.render_training_plot(path, history, [], clip_eps=0.2, update_history=updates)
            with Image.open(path) as png:
                png.verify()
        self.assertEqual(captured["axes"], 7)
        self.assertEqual(captured["scale"], "symlog")
        self.assertEqual(captured["ratios"]["Mean raw ratio"][0], 1.25)
        self.assertEqual(captured["ratios"]["Mean clamped ratio"][0], 1.0)
        self.assertTrue(math.isnan(captured["ratios"]["Mean raw ratio"][1]))
        self.assertEqual(captured["advantages"]["Std (population)"], [1.0, 0.0, 1.0])
        self.assertEqual(captured["signs"]["All-zero groups"], [0.0, 100.0, 0.0])

    def test_gradient_matches_full_batch_with_skipped_groups_and_short_batch(self):
        for size in (1, 2, 5):
            with self.subTest(batch_size=size):
                actual = copy.deepcopy(self.model)
                expected = copy.deepcopy(self.model)
                old = exp.clone_frozen_policy(actual)
                groups = [rollouts() for _ in range(size)]
                rewards = [[2.0, 0.0] for _ in range(size)]
                if size > 1:
                    # The zero contribution must still count in the denominator.
                    groups[-1] = [rollouts()[0], rollouts()[0]]
                    rewards[-1] = [2.0, 2.0]
                losses = []
                for group, reward in zip(groups, rewards):
                    r = torch.tensor(reward)
                    advantages = (r - r.mean()) / (r.std() + 1e-4)
                    for rollout, a in zip(group, advantages):
                        logp = sequence_logprob(
                            expected, rollout.token_ids, prompt_length=rollout.prompt_length
                        )
                        response_length = rollout.token_ids.numel() - rollout.prompt_length
                        losses.append(-a * logp / response_length)
                torch.stack(losses).mean().backward()
                expected_norm = float(
                    torch.nn.utils.clip_grad_norm_(expected.parameters(), max_norm=1.0)
                )
                torch.optim.SGD(expected.parameters(), lr=0.01).step()
                optimizer = torch.optim.SGD(actual.parameters(), lr=0.01)
                before = copy.deepcopy(actual.state_dict())
                samples = iter([r for group in groups for r in group])

                def sample(*args, **kwargs):
                    # There must be no weight update before all tasks are sampled.
                    for key, value in actual.state_dict().items():
                        torch.testing.assert_close(value, before[key], rtol=0, atol=0)
                    return next(samples)

                with (
                    patch.object(exp, "sample_response", side_effect=sample),
                    patch.object(optimizer, "step", wraps=optimizer.step) as step,
                ):
                    result = exp.train_on_task_batch(
                        actual,
                        self.tok,
                        [self.row] * size,
                        optimizer=optimizer,
                        config=self.cfg,
                        old_policy=old,
                    )
                step.assert_called_once()
                self.assertAlmostEqual(result["grad_norm"], expected_norm, places=5)
                for a, b in zip(actual.parameters(), expected.parameters()):
                    torch.testing.assert_close(a, b, rtol=1e-5, atol=1e-6)
                self.assertEqual(sum(g["skipped"] for g in result["groups"]), int(size > 1))
                self.assertTrue(all(p.grad is None for p in actual.parameters()))
                self.assertTrue(all(p.grad is None for p in old.parameters()))

    def test_all_skipped_preserves_weights_and_adam_state(self):
        optimizer = torch.optim.AdamW(self.model.parameters(), lr=0.01, weight_decay=0.1)
        old = exp.clone_frozen_policy(self.model)
        with patch.object(exp, "sample_response", side_effect=rollouts()):
            exp.train_on_task_batch(
                self.model,
                self.tok,
                [self.row],
                optimizer=optimizer,
                config=self.cfg,
                old_policy=old,
            )
        before = copy.deepcopy(self.model.state_dict())
        state = copy.deepcopy(optimizer.state_dict())
        with (
            patch.object(exp, "sample_response", side_effect=[rollouts()[0]] * 10),
            patch.object(optimizer, "step", wraps=optimizer.step) as step,
        ):
            result = exp.train_on_task_batch(
                self.model,
                self.tok,
                [self.row] * 5,
                optimizer=optimizer,
                config=self.cfg,
                old_policy=old,
            )
        step.assert_not_called()
        self.assertTrue(result["skipped"])
        self.assertEqual(result["advantage_sample_count"], 10)
        self.assertEqual(result["advantage_group_count"], 5)
        self.assertEqual(result["advantage_std"], 0.0)
        self.assertEqual(result["zero_advantage_group_fraction"], 1.0)
        for key, value in self.model.state_dict().items():
            torch.testing.assert_close(value, before[key], rtol=0, atol=0)
        for key, value in state["state"].items():
            for field in value:
                torch.testing.assert_close(
                    value[field], optimizer.state_dict()["state"][key][field]
                )

    def test_failure_discards_partial_accumulation(self):
        optimizer = torch.optim.SGD(self.model.parameters(), lr=0.01)
        old = exp.clone_frozen_policy(self.model)
        before = copy.deepcopy(self.model.state_dict())
        with patch.object(
            exp, "sample_response", side_effect=rollouts() + [RuntimeError("sampling failed")]
        ):
            with self.assertRaisesRegex(RuntimeError, "sampling failed"):
                exp.train_on_task_batch(
                    self.model,
                    self.tok,
                    [self.row] * 2,
                    optimizer=optimizer,
                    config=self.cfg,
                    old_policy=old,
                )
        self.assertTrue(self.model.training)
        self.assertTrue(all(p.grad is None for p in self.model.parameters()))
        for key, value in self.model.state_dict().items():
            torch.testing.assert_close(value, before[key], rtol=0, atol=0)

    def test_old_refresh_and_full_eval_at_task_boundaries(self):
        # A custom eval interval splits batches: 3 + 3 + 1, two updates each.
        snapshots = []

        def sample(old, *args, **kwargs):
            snapshots.append(next(old.parameters()).detach().clone())
            return rollouts()[(len(snapshots) - 1) % 2]

        cfg = replace(
            self.cfg,
            steps=7,
            eval_every=3,
            eval_before=True,
            eval_after=True,
            checkpoint_every=3,
            plot_every=3,
        )
        eval_rows = [{"problem": f"eval {i}", "answer": "4"} for i in range(500)]
        eval_result = EvaluationResult(
            num_correct=1, num_examples=500, accuracy=0.002, records=[], elapsed_seconds=0.1
        )
        with tempfile.TemporaryDirectory() as directory:
            dest = Path(directory) / "run"
            with (
                patch.object(exp, "sample_response", side_effect=sample),
                patch.object(exp, "evaluate_math500", return_value=eval_result) as evaluate,
            ):
                report = exp.train(
                    self.model,
                    self.tok,
                    train_data=[self.row],
                    config=cfg,
                    output_dir=dest,
                    eval_data=eval_rows,
                )
            self.assertEqual([e["step"] for e in report["evaluations"]], [0, 3, 6, 7])
            self.assertTrue(
                all(len(call.kwargs["math_data"]) == 500 for call in evaluate.call_args_list)
            )
            self.assertEqual(report["updates"], 6)
            self.assertEqual(report["completed_steps"], 7)
            self.assertEqual(report["completed_batches"], 3)
            self.assertEqual(report["processed_groups"], 14)
            self.assertEqual(report["skipped_groups"], 0)
            self.assertEqual(report["skipped_updates"], 0)
            for update in report["optimizer_history"]:
                self.assertGreater(update["ratio_sample_count"], 0)
                self.assertTrue(0.8 <= update["policy_ratio_clipped"] <= 1.2)
                batch_size = update["batch_end"] - update["batch_start"] + 1
                self.assertEqual(update["advantage_sample_count"], batch_size * cfg.num_rollouts)
                self.assertEqual(update["advantage_group_count"], batch_size)
                self.assertEqual(update["zero_advantage_group_fraction"], 0.0)
            records = [
                json.loads(line) for line in (dest / "metrics.jsonl").read_text().splitlines()
            ]
            self.assertEqual([r["step"] for r in records], [1, 2, 3] * 2 + [4, 5, 6] * 2 + [7, 7])
            self.assertEqual([r["plot_step"] for r in records], [i / 2 for i in range(1, 15)])
            self.assertEqual([r["batch_size"] for r in records], [3] * 12 + [1] * 2)
            token_count = sum(r["generated_tokens"] for r in records)
            self.assertEqual(report["cumulative_generated_tokens"], token_count)
            self.assertEqual(report["cumulative_train_tokens"], token_count)
            for start, stop in ((0, 12), (12, 24), (24, 28)):
                for i in range(start + 1, stop):
                    torch.testing.assert_close(snapshots[start], snapshots[i], atol=0, rtol=0)
            self.assertFalse(torch.equal(snapshots[0], snapshots[12]))
            self.assertEqual(set(report["checkpoints"]), {"model_best.pth", "model_last.pth"})
            saved = torch.load(dest / "model_last.pth", weights_only=True)
            for key, value in self.model.state_dict().items():
                torch.testing.assert_close(value, saved[key])
            self.assertTrue((dest / "training.png").exists())

    def test_default_schedule_and_cli(self):
        args = exp.build_parser().parse_args([])
        self.assertEqual(args.eval_every, 50)
        self.assertEqual(args.gradient_accumulation_steps, 5)
        with self.assertRaisesRegex(ValueError, "gradient_accumulation_steps"):
            replace(self.cfg, gradient_accumulation_steps=0).validate()

        # Exercise 50/100 boundaries with actual loop/logging, but no costly eval.
        cfg = replace(
            self.cfg,
            steps=101,
            inner_epochs=1,
            eval_every=args.eval_every,
            eval_before=True,
            eval_after=True,
            checkpoint_every=0,
        )
        with tempfile.TemporaryDirectory() as directory:
            with (
                patch.object(exp, "sample_response", side_effect=rollouts() * 101),
                patch.object(exp, "render_training_plot"),
                patch.object(
                    exp,
                    "evaluate_math500",
                    return_value=EvaluationResult(
                        num_correct=0, num_examples=1, accuracy=0.0, records=[], elapsed_seconds=0.0
                    ),
                ),
            ):
                report = exp.train(
                    self.model,
                    self.tok,
                    train_data=[self.row],
                    config=cfg,
                    output_dir=Path(directory) / "run",
                    eval_data=[{"problem": "eval", "answer": "4"}],
                )
        self.assertEqual([e["step"] for e in report["evaluations"]], [0, 50, 100, 101])
        self.assertEqual(report["updates"], 21)
        self.assertEqual(report["processed_groups"], 101)


if __name__ == "__main__":
    unittest.main()
