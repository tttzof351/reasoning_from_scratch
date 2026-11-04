"""Clipping, Base format reward and frozen old-policy lifecycle."""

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
from src.rl_common import Rollout, sequence_logprob, group_advantages
from src.train_rl_advance import (
    TrainConfig,
    thinking_format_score,
    clone_frozen_policy,
    clipped_sequence_loss,
    render_thinking_prompt,
    train_on_task,
    train,
)


class AdvancedTrainingTests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(42)
        self.model = tiny_model()
        self.tok = TinyTokenizer()
        self.row = {"problem": "1+1?", "answer": "2"}
        self.cfg = TrainConfig(
            steps=1, num_rollouts=2, max_new_tokens=8, eval_every=0, eval_after=False, clip_eps=0.2
        )

    def test_clipped_objective_gradients_and_detach(self):
        # Positive A upper clipping, negative A lower clipping, and active branches.
        for ratio, adv, value, grad in [
            (2.0, 1.0, -1.2, 0.0),
            (0.5, -1.0, 0.8, 0.0),
            (2.0, -1.0, 2.0, 2.0),
            (0.5, 1.0, -0.5, -0.5),
        ]:
            x = torch.tensor(math.log(ratio), requires_grad=True)
            old = torch.tensor(0.0, requires_grad=True)
            a = torch.tensor(adv, requires_grad=True)
            loss, actual_ratio = clipped_sequence_loss(
                logp=x, advantage=a, old_logp=old, clip_eps=0.2
            )
            loss.backward()
            self.assertAlmostEqual(loss.item(), value, places=6)
            self.assertAlmostEqual(x.grad.item(), grad, places=6)
            self.assertIsNone(old.grad)
            self.assertIsNone(a.grad)
        with self.assertRaises(FloatingPointError):
            clipped_sequence_loss(
                logp=torch.tensor(1000.0),
                advantage=torch.tensor(1.0),
                old_logp=torch.tensor(0.0),
                clip_eps=0.2,
            )

    def test_single_nonempty_thinking_block(self):
        for text in (
            "<think>x</think>",
            " \n<think>\nx\n</think>\n",
            r"<think>1+1=2</think>\boxed{2}",
        ):
            with self.subTest(text=text):
                self.assertEqual(thinking_format_score(text), 1)
        for text in (
            "",
            "<think>x",
            "</think>",
            "</think><think>x",
            "<thinking>x</thinking>",
            "<think></think>",
            "<think> \n\t\u00a0</think>",
            "<think> </think>\n" * 100,
            "<think>x</think><think>y</think>",
            "<think><think>x</think></think>",
            "<think>x</think><think>",
            "<think>x</think></think>",
        ):
            with self.subTest(text=text):
                self.assertEqual(thinking_format_score(text), 0)
        self.assertIn("inside <think> and </think>", render_thinking_prompt("x"))

    def test_real_base_alternative_tokenizations(self):
        from src.tokenizer import Qwen3Tokenizer, DEFAULT_TOKENIZER_PATH

        if not DEFAULT_TOKENIZER_PATH.exists():
            self.skipTest("Local Base tokenizer not downloaded")
        tokenizer = Qwen3Tokenizer()
        # Actual generated marker IDs from the failed experiment. 397 includes
        # a trailing newline; 366/690 include a leading space.
        for opening, closing in (
            ([27, 26865, 397], [522, 26865, 397]),
            ([366, 26865, 29], [690, 26865, 29]),
        ):
            with self.subTest(opening=opening):
                self.assertEqual(thinking_format_score(tokenizer.decode(opening + closing)), 0)
                content = tokenizer.encode("1+1=2", chat_wrapped=False)
                self.assertEqual(
                    thinking_format_score(tokenizer.decode(opening + content + closing)), 1
                )
        self.assertEqual(
            thinking_format_score(
                tokenizer.decode(tokenizer.encode("<think></think>", chat_wrapped=False))
            ),
            0,
        )

    def test_invalid_format_does_not_erase_correctness_reward(self):
        correct, wrong = rollouts()
        correct.response_text = r"<think> </think>\boxed{2}"
        wrong.response_text = "<think> </think>\n" * 100 + r"\boxed{3}"
        for conditional in (True,):
            with self.subTest(conditional=conditional):
                old = clone_frozen_policy(self.model)
                with patch("src.train_rl_advance.sample_response", side_effect=[correct, wrong]):
                    result = train_on_task(
                        self.model,
                        self.tok,
                        self.row,
                        optimizer=torch.optim.SGD(self.model.parameters(), lr=0.01),
                        config=replace(self.cfg),
                        old_policy=old,
                    )
                self.assertEqual(result["rewards"], [1.0, 0.0])
                self.assertEqual([s["format_reward"] for s in result["samples"]], [0.0, 0.0])
                self.assertEqual([s["format_bonus"] for s in result["samples"]], [0.0, 0.0])

    def test_conditional_bonus_and_prompt_exclusion(self):
        wrong_format = rollouts()[0]
        wrong_format.response_text = r"<think>x</think>\boxed{3}"
        # Markers only in prompt must not earn reward.
        prompt_only = Rollout(
            token_ids=torch.tensor([5, 6, 7, 8, 3, 15]),
            prompt_length=4,
            response_text=r"\boxed{2}",
            stop_reason="eos",
        )
        for expected in ([0.0, 1.0],):
            old = clone_frozen_policy(self.model)
            with patch(
                "src.train_rl_advance.sample_response", side_effect=[wrong_format, prompt_only]
            ):
                result = train_on_task(
                    self.model,
                    self.tok,
                    self.row,
                    optimizer=torch.optim.SGD(self.model.parameters(), lr=0.01),
                    config=replace(self.cfg),
                    old_policy=old,
                )
            self.assertEqual(result["rewards"], expected)
            self.assertEqual([r["format_reward"] for r in result["samples"]], [1.0, 0.0])
            self.assertTrue(all(p.grad is None for p in old.parameters()))

    def test_accumulated_gradient_matches_batch_objective(self):
        old = clone_frozen_policy(self.model)
        expected_model = copy.deepcopy(self.model)
        adv = group_advantages(torch.tensor([2.0, 0.0]))
        losses = []
        for r, a in zip(rollouts(), adv):
            with torch.no_grad():
                old_logp = sequence_logprob(old, r.token_ids, prompt_length=r.prompt_length)
            loss, _ = clipped_sequence_loss(
                logp=sequence_logprob(expected_model, r.token_ids, prompt_length=r.prompt_length),
                advantage=a,
                old_logp=old_logp,
                clip_eps=0.2,
            )
            losses.append(loss)
        torch.stack(losses).mean().backward()
        torch.nn.utils.clip_grad_norm_(expected_model.parameters(), max_norm=1.0)
        torch.optim.SGD(expected_model.parameters(), lr=0.01).step()
        with patch("src.train_rl_advance.sample_response", side_effect=rollouts()):
            result = train_on_task(
                self.model,
                self.tok,
                self.row,
                optimizer=torch.optim.SGD(self.model.parameters(), lr=0.01),
                config=self.cfg,
                old_policy=old,
            )
        self.assertAlmostEqual(result["policy_ratio"], 1.0)
        for p, q in zip(self.model.parameters(), expected_model.parameters()):
            torch.testing.assert_close(p, q, rtol=1e-5, atol=1e-6)

    def test_old_refresh_resampling_eval_template_and_checkpoints(self):
        snapshots, prompts = [], []

        def sample(old, tokenizer, prompt, **kwargs):
            snapshots.append(next(old.parameters()).detach().clone())
            prompts.append(prompt)
            return rollouts()[(len(snapshots) - 1) % 2]

        cfg = replace(
            self.cfg,
            steps=2,
            eval_before=True,
            eval_after=True,
            eval_every=1,
            checkpoint_every=1,
            eval_max_new_tokens=1,
            learning_rate=0.001,
        )
        with tempfile.TemporaryDirectory() as directory:
            dest = Path(directory) / "run"
            with patch("src.train_rl_advance.sample_response", side_effect=sample):
                result = train(
                    self.model,
                    self.tok,
                    train_data=[self.row],
                    config=cfg,
                    output_dir=dest,
                    eval_data=[{"problem": "test task", "answer": "4"}],
                )
            self.assertEqual(len(snapshots), 8)  # 2 tasks * 2 inner updates * 2 rollouts
            for i in range(1, 4):
                torch.testing.assert_close(snapshots[0], snapshots[i], atol=0, rtol=0)
            self.assertFalse(torch.equal(snapshots[0], snapshots[4]))
            self.assertEqual(prompts[0], render_thinking_prompt(self.row["problem"]))
            evaluation = json.loads((dest / "eval_000002.json").read_text())
            self.assertEqual(
                evaluation["records"][0]["prompt"], render_thinking_prompt("test task")
            )
            self.assertEqual(result["updates"], 4)
            self.assertEqual(result["format_reward_parser"], "decoded_single_nonempty_block_v2")
            self.assertEqual([e["step"] for e in result["evaluations"]], [0, 1, 2])
            self.assertEqual(len(result["checkpoints"]), 2)
            self.assertTrue((dest / "training.png").exists())
            metrics = [
                json.loads(line) for line in (dest / "metrics.jsonl").read_text().splitlines()
            ]
            self.assertEqual([m["inner_epoch"] for m in metrics], [1, 2, 1, 2])
            self.assertNotAlmostEqual(metrics[1]["policy_ratio"], 1.0, places=5)

    def test_skip_and_invalid_old(self):
        old = clone_frozen_policy(self.model)
        before = copy.deepcopy(self.model.state_dict())
        optimizer = torch.optim.AdamW(self.model.parameters(), lr=0.01)
        with patch("src.train_rl_advance.sample_response", side_effect=[rollouts()[0]] * 2):
            result = train_on_task(
                self.model,
                self.tok,
                self.row,
                optimizer=optimizer,
                config=replace(self.cfg),
                old_policy=old,
            )
        self.assertTrue(result["skipped"])
        for name, value in self.model.state_dict().items():
            torch.testing.assert_close(value, before[name], rtol=0, atol=0)
        with self.assertRaises(ValueError):
            train_on_task(
                self.model,
                self.tok,
                self.row,
                optimizer=optimizer,
                config=self.cfg,
                old_policy=self.model,
            )


if __name__ == "__main__":
    unittest.main()
