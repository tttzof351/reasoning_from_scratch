"""Training correctness on a tiny Qwen; no downloads or real weight mutations."""

import copy
from dataclasses import replace
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import torch

from helpers import tiny_model, TinyTokenizer, fixed_rollouts
from src.train_rl_simple import TrainConfig, policy_loss, train, train_on_task
from src.rl_common import (
    group_advantages,
    clean_train_data,
    sample_response,
    sequence_logprob,
    top_p_filter,
)

from src.verify_math_500 import verify_response


class TrainingTests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(42)
        self.model = tiny_model()
        self.tokenizer = TinyTokenizer()
        self.config = TrainConfig(
            steps=1, num_rollouts=2, max_new_tokens=2, eval_every=0, eval_after=False
        )
        self.row = {"problem": "1+1?", "answer": "2"}

    def test_strict_reward_does_not_change_eval(self):
        self.assertEqual(verify_response("answer: 2", expected_answer="2").reward, 1)
        self.assertEqual(
            verify_response("answer: 2", expected_answer="2", require_boxed=True).reward, 0
        )
        self.assertEqual(
            verify_response(r"\boxed{4/6}", expected_answer="2/3", require_boxed=True).reward, 1
        )
        self.assertEqual(
            verify_response(r"\boxed{}", expected_answer="2", require_boxed=True).reward, 0
        )
        with self.assertRaises(ValueError):
            verify_response("", expected_answer="", require_boxed=True)

    def test_logprob_mask_eos_and_gradient_match_manual(self):
        ids = torch.tensor([1, 2, 3, 15])
        other = copy.deepcopy(self.model)
        actual = sequence_logprob(self.model, ids, prompt_length=2)
        logits = other(ids[None])[0].log_softmax(-1)
        expected = logits[1, 3] + logits[2, 15]
        torch.testing.assert_close(actual, expected)
        actual.backward()
        expected.backward()
        for p, q in zip(self.model.parameters(), other.parameters()):
            torch.testing.assert_close(p.grad, q.grad, rtol=1e-5, atol=1e-6)
        with self.assertRaises(ValueError):
            sequence_logprob(self.model, ids, prompt_length=4)

    def test_top_p_and_sampling_eos_restore_mode(self):
        probs = torch.tensor([[0.1, 0.6, 0.3]])
        torch.testing.assert_close(
            top_p_filter(probs, top_p=0.7), torch.tensor([[0.0, 2 / 3, 1 / 3]])
        )
        torch.testing.assert_close(top_p_filter(probs, top_p=1), probs)
        with patch("torch.multinomial", return_value=torch.tensor([[15]])):
            roll = sample_response(self.model, self.tokenizer, "x", max_new_tokens=2)
        self.assertEqual(roll.token_ids.tolist(), [1, 2, 15])
        self.assertEqual(roll.stop_reason, "eos")
        self.assertTrue(self.model.training)
        self.assertEqual(self.model.current_pos, 0)
        with patch("torch.multinomial", return_value=torch.tensor([[3]])):
            roll = sample_response(self.model, self.tokenizer, "x", max_new_tokens=2)
        self.assertEqual(roll.stop_reason, "max_new_tokens")
        self.assertEqual(roll.token_ids.tolist(), [1, 2, 3, 3])

    def test_advantages(self):
        actual = group_advantages(torch.tensor([1.0, 1.0, 0.0, 0.0]))
        torch.testing.assert_close(
            actual, torch.tensor([0.8658754, 0.8658754, -0.8658754, -0.8658754])
        )
        self.assertEqual(group_advantages(torch.ones(4)).tolist(), [0.0] * 4)
        with self.assertRaises(ValueError):
            group_advantages(torch.ones(1))

    def test_sequential_backward_matches_group_loss(self):
        other = copy.deepcopy(self.model)
        opt = torch.optim.SGD(self.model.parameters(), lr=0.01)
        opt_other = torch.optim.SGD(other.parameters(), lr=0.01)
        rolls = fixed_rollouts()
        adv = group_advantages(torch.tensor([1.0, 0.0]))
        loss = (
            -torch.stack(
                [sequence_logprob(other, r.token_ids, prompt_length=r.prompt_length) for r in rolls]
            )
            .mul(adv)
            .mean()
        )
        loss.backward()
        torch.nn.utils.clip_grad_norm_(other.parameters(), max_norm=1.0)
        opt_other.step()
        with patch("src.train_rl_simple.sample_response", side_effect=rolls):
            metrics = train_on_task(
                self.model, self.tokenizer, self.row, optimizer=opt, config=self.config
            )
        self.assertFalse(metrics["skipped"])
        for p, q in zip(self.model.parameters(), other.parameters()):
            torch.testing.assert_close(p, q, atol=1e-6, rtol=1e-5)

    def test_zero_adv_skip_preserves_adam_state_and_weights(self):
        opt = torch.optim.AdamW(self.model.parameters(), lr=0.01)
        with patch("src.train_rl_simple.sample_response", side_effect=fixed_rollouts()):
            train_on_task(self.model, self.tokenizer, self.row, optimizer=opt, config=self.config)
        before = copy.deepcopy(self.model.state_dict())
        state = copy.deepcopy(opt.state_dict())
        with patch("src.train_rl_simple.sample_response", side_effect=[fixed_rollouts()[0]] * 2):
            metrics = train_on_task(
                self.model,
                self.tokenizer,
                self.row,
                optimizer=opt,
                config=replace(
                    self.config,
                ),
            )
        self.assertTrue(metrics["skipped"])
        for name, weight in self.model.state_dict().items():
            torch.testing.assert_close(weight, before[name], rtol=0, atol=0)
        for key, value in state["state"].items():
            for field in value:
                torch.testing.assert_close(value[field], opt.state_dict()["state"][key][field])

    def test_steps_schedule_data_order_checkpoints_and_png(self):
        from PIL import Image

        rows = [{"problem": f"problem {i}", "answer": "2", "unique_id": i} for i in range(3)]
        with tempfile.TemporaryDirectory() as directory:
            dest = Path(directory) / "run"
            cfg = replace(
                self.config,
                steps=4,
                eval_every=2,
                checkpoint_every=2,
                eval_before=True,
                eval_after=True,
                eval_max_new_tokens=1,
            )
            with patch("src.train_rl_simple.sample_response", side_effect=fixed_rollouts() * 4):
                result = train(
                    self.model,
                    self.tokenizer,
                    train_data=rows,
                    config=cfg,
                    output_dir=dest,
                    eval_data=[{"problem": "test", "answer": "4"}],
                )
            records = [
                json.loads(line) for line in (dest / "metrics.jsonl").read_text().splitlines()
            ]
            self.assertEqual([r["unique_id"] for r in records], [0, 1, 2, 0])
            self.assertEqual([r["step"] for r in records], [1, 2, 3, 4])
            self.assertEqual([e["step"] for e in result["evaluations"]], [0, 2, 4])
            self.assertEqual(set(result["checkpoints"]), {"model_best.pth", "model_last.pth"})
            self.assertEqual(len(list(dest.glob("*.pth"))), 2)
            self.assertEqual(result["checkpoint_details"]["last"]["step"], 4)
            saved = torch.load(dest / "model_last.pth", weights_only=True)
            for name, value in self.model.state_dict().items():
                torch.testing.assert_close(value, saved[name])
            with Image.open(dest / "training.png") as image:
                image.verify()
            self.assertEqual(result["status"], "completed")
            with self.assertRaises(FileExistsError):
                train(
                    self.model, self.tokenizer, train_data=rows, config=self.config, output_dir=dest
                )

    def test_only_best_and_last_retained_in_both_trainers(self):
        import importlib
        from src.verify_math_500 import EvaluationResult

        for module_name in ("src.train_rl_simple", "src.train_rl_advance"):
            with self.subTest(module=module_name), tempfile.TemporaryDirectory() as directory:
                module = importlib.import_module(module_name)
                model = tiny_model()
                cfg = module.TrainConfig(
                    steps=3,
                    num_rollouts=2,
                    max_new_tokens=2,
                    eval_every=1,
                    eval_before=True,
                    eval_after=True,
                    checkpoint_every=1,
                )
                snapshots = []
                scores = iter([0.2, 0.6, 0.6, 0.4])

                def evaluate(*args, **kwargs):
                    snapshots.append(copy.deepcopy(model.state_dict()))
                    accuracy = next(scores)
                    return EvaluationResult(
                        num_correct=int(10 * accuracy),
                        num_examples=10,
                        accuracy=accuracy,
                        records=[],
                        elapsed_seconds=0.0,
                    )

                dest = Path(directory) / "run"
                repeats = 3 * getattr(cfg, "inner_epochs", 1)
                with (
                    patch(module_name + ".sample_response", side_effect=fixed_rollouts() * repeats),
                    patch(module_name + ".evaluate_math500", side_effect=evaluate),
                ):
                    result = module.train(
                        model,
                        self.tokenizer,
                        train_data=[self.row],
                        config=cfg,
                        output_dir=dest,
                        eval_data=[{"problem": "test", "answer": "4"}],
                    )
                targets_per_step = 4 * getattr(
                    cfg, "inner_epochs", 1
                )  # 2 answers, 2 targets each incl EOS
                self.assertEqual(result["cumulative_train_tokens"], 3 * targets_per_step)
                self.assertEqual(result["cumulative_generated_tokens"], 3 * targets_per_step)
                self.assertEqual(
                    [e["cumulative_train_tokens"] for e in result["evaluations"]],
                    [i * targets_per_step for i in range(4)],
                )
                records = [
                    json.loads(line) for line in (dest / "metrics.jsonl").read_text().splitlines()
                ]
                self.assertEqual(
                    [r["cumulative_train_tokens"] for r in records],
                    [4 * i for i in range(1, len(records) + 1)],
                )
                self.assertEqual(result["best_step"], 1)  # A tie keeps the earlier best.
                self.assertEqual(result["best_accuracy"], 0.6)
                self.assertEqual(
                    {p.name for p in dest.glob("*.pth")}, {"model_best.pth", "model_last.pth"}
                )
                for filename, expected in [
                    ("model_best.pth", snapshots[1]),
                    ("model_last.pth", snapshots[3]),
                ]:
                    actual = torch.load(dest / filename, weights_only=True)
                    for key in expected:
                        torch.testing.assert_close(actual[key], expected[key], rtol=0, atol=0)

    def test_response_token_counters_include_eos_and_exclude_skips(self):
        from src.train_rl_simple import record_token_counts

        report = {"cumulative_train_tokens": 0, "cumulative_generated_tokens": 0}
        for skipped, expected_train, expected_generated in [
            (False, 5, 5),
            (True, 5, 10),
            (False, 10, 15),
        ]:
            metrics = {
                "samples": [{"generated_tokens": 2}, {"generated_tokens": 3}],
                "skipped": skipped,
                "zero_advantage": True,
            }
            record_token_counts(metrics, report)
            self.assertEqual(metrics["train_tokens"], 0 if skipped else 5)
            self.assertEqual(metrics["generated_tokens"], 5)
            self.assertEqual(metrics["cumulative_train_tokens"], expected_train)
            self.assertEqual(report["cumulative_generated_tokens"], expected_generated)

    def test_checkpoint_written_before_interrupted_eval(self):
        with tempfile.TemporaryDirectory() as directory:
            dest = Path(directory) / "run"
            cfg = replace(self.config, eval_every=1)
            with (
                patch("src.train_rl_simple.sample_response", side_effect=fixed_rollouts()),
                patch("src.train_rl_simple.evaluate_math500", side_effect=KeyboardInterrupt),
            ):
                with self.assertRaises(KeyboardInterrupt):
                    train(
                        self.model,
                        self.tokenizer,
                        train_data=[self.row],
                        config=cfg,
                        output_dir=dest,
                        eval_data=[{"problem": "test", "answer": "4"}],
                    )
            report = json.loads((dest / "report.json").read_text())
            self.assertEqual(report["status"], "interrupted")
            self.assertEqual(report["completed_steps"], 1)
            self.assertTrue((dest / "model_last.pth").exists())

    def test_weighted_ce_and_no_obsolete_flags(self):
        from src.train_rl_simple import build_parser
        import contextlib, io

        logp = torch.tensor(-2.0, requires_grad=True)
        adv = torch.tensor(-0.5, requires_grad=True)
        loss = policy_loss(logp, advantage=adv)
        loss.backward()
        self.assertEqual(loss.item(), -1.0)
        self.assertEqual(logp.grad.item(), 0.5)
        self.assertIsNone(adv.grad)
        for flag in (
            "--epochs",
            "--train-limit",
            "--clip-ratio",
            "--kl-coeff",
            "--format-reward-weight",
        ):
            with contextlib.redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
                build_parser().parse_args([flag, "2"])

    def test_validation_and_failed_run_report(self):
        with self.assertRaises(ValueError):
            replace(self.config, num_rollouts=1).validate()
        with self.assertRaises(ValueError):
            replace(self.config, steps=0).validate()
        with self.assertRaises(ValueError):
            clean_train_data([{"problem": "x", "answer": ""}])
        prepared = clean_train_data([self.row, {"problem": "x", "answer": "", "unique_id": 8}])
        rows, skipped = prepared.examples, prepared.skipped_answer_ids
        self.assertEqual(skipped, [8])
        with tempfile.TemporaryDirectory() as directory:
            dest = Path(directory) / "run"
            with patch(
                "src.train_rl_simple.sample_response", side_effect=RuntimeError("failed sampling")
            ):
                with self.assertRaises(RuntimeError):
                    train(
                        self.model,
                        self.tokenizer,
                        train_data=rows,
                        config=self.config,
                        output_dir=dest,
                    )
            self.assertTrue(self.model.training)
            self.assertEqual(json.loads((dest / "report.json").read_text())["status"], "failed")


if __name__ == "__main__":
    unittest.main()
