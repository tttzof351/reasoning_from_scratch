"""Check cache correctness using a tiny model, without downloading weights."""

from dataclasses import replace
import unittest

import torch

from src.qwen3_06b import KVCache, QWEN_CONFIG_06_B, Qwen3Model, generate_greedy


class InferenceTests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(42)
        self.model = Qwen3Model(
            replace(
                QWEN_CONFIG_06_B,
                vocab_size=32,
                context_length=16,
                emb_dim=16,
                n_heads=4,
                n_kv_groups=2,
                head_dim=4,
                n_layers=2,
                hidden_dim=32,
                dtype=torch.float32,
            )
        ).eval()

    @torch.inference_mode()
    def test_cached_logits_match_full_sequence(self):
        tokens = torch.tensor([[1, 2, 3, 4, 5]])
        expected = self.model(tokens)
        cache = KVCache(self.model.cfg.n_layers)
        actual = torch.cat(
            [
                self.model(tokens[:, :2], cache),
                self.model(tokens[:, 2:4], cache),
                self.model(tokens[:, 4:], cache),
            ],
            dim=1,
        )
        torch.testing.assert_close(actual, expected, atol=1e-6, rtol=1e-5)

    @torch.inference_mode()
    def test_generation_matches_uncached_and_resets(self):
        tokens = torch.tensor([[1, 2, 3]])
        expected = []
        for _ in range(4):
            next_id = self.model(tokens)[:, -1].argmax(dim=-1, keepdim=True)
            expected.append(next_id.item())
            tokens = torch.cat([tokens, next_id], dim=1)
        for _ in range(2):
            self.assertEqual(
                generate_greedy(self.model, [1, 2, 3], max_new_tokens=4).token_ids, expected
            )
        self.assertEqual(
            generate_greedy(
                self.model, [1, 2, 3], max_new_tokens=4, eos_token_id=expected[0]
            ).token_ids,
            [],
        )

    def test_generation_limits(self):
        self.assertEqual(generate_greedy(self.model, [1], max_new_tokens=0).token_ids, [])
        with self.assertRaises(ValueError):
            generate_greedy(self.model, [], max_new_tokens=1)
        with self.assertRaises(ValueError):
            generate_greedy(self.model, [1], max_new_tokens=-1)
        with self.assertRaises(ValueError):
            generate_greedy(self.model, [1] * 16, max_new_tokens=2)
        self.assertEqual(len(generate_greedy(self.model, [1] * 16, max_new_tokens=1).token_ids), 1)

    def test_stop_metadata(self):
        limited = generate_greedy(self.model, [1, 2, 3], max_new_tokens=2)
        self.assertEqual(limited.stop_reason, "max_new_tokens")
        self.assertEqual(limited.generated_tokens, 2)
        self.assertEqual(len(limited.token_ids), 2)

        # EOS wins even when it is generated on the last allowed step.
        eos = generate_greedy(
            self.model, [1, 2, 3], max_new_tokens=1, eos_token_id=limited.token_ids[0]
        )
        self.assertEqual(eos.stop_reason, "eos")
        self.assertEqual(eos.generated_tokens, 1)
        self.assertEqual(eos.token_ids, [])

        zero = generate_greedy(self.model, [1], max_new_tokens=0)
        self.assertEqual(zero.stop_reason, "max_new_tokens")
        self.assertEqual(zero.generated_tokens, 0)
        self.assertEqual(zero.token_ids, [])


if __name__ == "__main__":
    unittest.main()
