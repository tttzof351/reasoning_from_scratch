"""Verifier and evaluation integration checks, without pretrained weights."""

import json
import io
from contextlib import redirect_stdout
from datetime import datetime, timezone
from pathlib import Path
import tempfile
import unittest
from unittest.mock import Mock, patch

import torch

from src.qwen3_06b import GenerationResult
from src.verify_math_500 import (
    evaluate_math500,
    evaluate_problem,
    extract_final_candidate,
    get_last_boxed,
    grade_answer,
    sympy_parser,
    verify_response,
    build_report,
    save_report,
    normalize_text,
    main,
)


class VerifierTests(unittest.TestCase):
    def test_nested_and_last_box(self):
        text = r"First \boxed{0}, finally \boxed{\frac{2}{3}}."
        self.assertEqual(get_last_boxed(text), r"\frac{2}{3}")
        result = verify_response(text, expected_answer="4/6")
        self.assertEqual(result.extracted, r"\frac{2}{3}")
        self.assertTrue(result.correct)
        self.assertEqual(result.reward, 1.0)

    def test_fallbacks(self):
        self.assertEqual(extract_final_candidate("First 3, then 14/3"), "14/3")
        self.assertEqual(extract_final_candidate("No numeric answer"), "No numeric answer")
        self.assertIsNone(get_last_boxed(r"\boxed{\frac{2}{3}"))
        self.assertEqual(verify_response("", expected_answer="2").reward, 0.0)
        self.assertEqual(verify_response(r"\boxed{3}", expected_answer="2").reward, 0.0)

    def test_equivalence(self):
        for pred, expected in [
            (r"\frac{14}{3}", "14/3"),
            ("(14/3, 2/3)", "(14/3, 4/6)"),
            ("2(x+1)", "2*x+2"),
            (r"\sqrt{4}", "2"),
            ("0.5", "1/2"),
        ]:
            with self.subTest(pred=pred):
                self.assertTrue(grade_answer(pred, expected))
        self.assertFalse(grade_answer("(1, 2)", "(2, 1)"))
        self.assertFalse(grade_answer("", ""))

    def test_latex_pi_equivalence_and_reward(self):
        expected = r"\left(3, \frac{\pi}{2}\right)"
        for pred in [r"(3, \pi/2)", "(3, pi/2)", r"(3, \frac{2\pi}{4})"]:
            with self.subTest(pred=pred):
                self.assertTrue(grade_answer(pred, expected))
                self.assertTrue(grade_answer(expected, pred))
                self.assertEqual(
                    verify_response(
                        r"\boxed{" + pred + "}", expected_answer=expected, require_boxed=True
                    ).reward,
                    1.0,
                )
        self.assertTrue(grade_answer(r"2\pi", "pi+pi"))
        self.assertFalse(grade_answer("(3, pi)", expected))
        self.assertFalse(grade_answer("(pi/2, 3)", expected))
        self.assertFalse(grade_answer("p*i", r"\pi"))
        self.assertEqual(normalize_text(r"\piSomething"), r"\pisomething")

    def test_invalid_reference_and_non_math_input(self):
        with self.assertRaises(ValueError):
            verify_response("2", expected_answer="")
        for expr in ("__import__('os')", "x.__class__", "open('file')", "x[0]"):
            self.assertIsNone(sympy_parser(expr))


class EvaluationTests(unittest.TestCase):
    def setUp(self):
        self.model = torch.nn.Linear(1, 1)
        self.model.reset_decode_position = Mock()
        self.tokenizer = Mock()
        self.tokenizer.encode.return_value = [1, 2]
        self.tokenizer.eos_token_id = 99
        self.tokenizer.decode.return_value = r"\boxed{2}"
        self.row = {
            "problem": "Compute 1+1.",
            "answer": "2",
            "solution": "REFERENCE SOLUTION MUST NOT BE SENT",
            "unique_id": "test/1",
            "subject": "Algebra",
            "level": 1,
        }

    @patch("src.qwen3_06b.generate_greedy")
    def test_mode_restoration_and_prompt(self, generate):
        def rollout(model, *args, **kwargs):
            model.eval()
            return GenerationResult(token_ids=[7], stop_reason="max_new_tokens", generated_tokens=1)

        generate.side_effect = rollout
        for training in (True, False):
            self.model.train(training)
            record = evaluate_problem(self.model, self.tokenizer, self.row)
            self.assertEqual(self.model.training, training)
            self.assertTrue(record["correct"])  # Truncation alone is not a failure.
            self.assertEqual(record["stop_reason"], "max_new_tokens")
            self.assertEqual(record["generated_tokens"], 1)
            self.assertNotIn(self.row["solution"], record["prompt"])
            self.assertIn("Question:\nCompute 1+1.\n\nAnswer:", record["prompt"])
            self.assertEqual(record["subject"], "Algebra")

    @patch("src.qwen3_06b.generate_greedy")
    def test_restore_after_failure(self, generate):
        def failed_rollout(model, *args, **kwargs):
            model.eval()
            raise RuntimeError("inference failed")

        generate.side_effect = failed_rollout
        with self.assertRaises(RuntimeError):
            evaluate_problem(self.model, self.tokenizer, self.row)
        self.assertTrue(self.model.training)
        self.model.reset_decode_position.assert_called_once()

    @patch(
        "src.qwen3_06b.generate_greedy",
        return_value=GenerationResult(token_ids=[7], stop_reason="eos", generated_tokens=2),
    )
    def test_accuracy_and_jsonl(self, generate):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "evaluation.jsonl"
            result = evaluate_math500(
                self.model,
                self.tokenizer,
                math_data=[self.row, {**self.row, "answer": "3"}],
                out_path=path,
                verbose=False,
            )
            self.assertEqual(
                (result.num_correct, result.num_examples, result.accuracy), (1, 2, 0.5)
            )
            records = [json.loads(line) for line in path.read_text().splitlines()]
            self.assertEqual(records, result.records)
            self.assertEqual(records[0]["generated_tokens"], 2)
            self.assertEqual(records[0]["output_tokens"], 1)
            started = datetime(2026, 10, 22, 12, 30, 45, tzinfo=timezone.utc)
            report = build_report(
                result,
                parameters={"limit": 2, "max_new_tokens": 2048},
                environment={"device": "cpu"},
                started_at=started,
                finished_at=started,
                setup_seconds=0.5,
                total_seconds=1.0,
            )
            summary = report["summary"]
            self.assertEqual(summary["accuracy"], 0.5)
            self.assertEqual(summary["accuracy_percent"], 50.0)
            self.assertEqual(summary["stop_reasons"], {"eos": 2})
            self.assertEqual(summary["generated_tokens_including_eos"], 4)
            self.assertEqual(summary["output_tokens_excluding_eos"], 2)
            self.assertEqual(summary["by_level"]["1"]["accuracy"], 0.5)
            self.assertEqual(summary["by_subject"]["Algebra"]["num_examples"], 2)
            report_path = save_report(report, reports_dir=Path(tmp) / "reports")
            self.assertTrue(report_path.name.startswith("verify_math_500_2026-10-22_12-30-45"))
            self.assertEqual(json.loads(report_path.read_text()), report)
            # Identical timestamps must not overwrite an earlier report.
            second_path = save_report(report, reports_dir=Path(tmp) / "reports")
            self.assertNotEqual(report_path, second_path)
            self.assertEqual(json.loads(report_path.read_text()), report)
            with self.assertRaises(FileExistsError):
                evaluate_math500(
                    self.model, self.tokenizer, math_data=[self.row], out_path=path, verbose=False
                )

    def test_reject_invalid_data(self):
        with self.assertRaises(ValueError):
            evaluate_math500(self.model, self.tokenizer, math_data=[], verbose=False)
        with self.assertRaises(ValueError):
            evaluate_math500(
                self.model, self.tokenizer, math_data=[{**self.row, "answer": ""}], verbose=False
            )

    @patch(
        "src.qwen3_06b.generate_greedy",
        return_value=GenerationResult(token_ids=[7], stop_reason="eos", generated_tokens=2),
    )
    def test_cli_cot_reaches_generation_and_report(self, generate):
        base_prompt = (
            "You are a helpful math assistant.\n"
            "Answer the question and write the final result on a new line as:\n"
            "\\boxed{ANSWER}\n\nQuestion:\nCompute 1+1.\n\nAnswer:"
        )
        with tempfile.TemporaryDirectory() as tmp:
            weights = Path(tmp) / "weights.pth"
            weights.touch()
            for cot in (False, True):
                with (
                    self.subTest(cot=cot),
                    patch(
                        "sys.argv", ["verify_math_500", "--limit", "1"] + (["--cot"] if cot else [])
                    ),
                    patch("src.verify_math_500.load_math_examples", return_value=[self.row]),
                    patch("src.qwen3_06b.load_model", return_value=self.model),
                    patch("src.qwen3_06b.DEFAULT_WEIGHTS_PATH", weights),
                    patch("src.tokenizer.Qwen3Tokenizer", return_value=self.tokenizer),
                    patch("src.verify_math_500.save_report") as save,
                    redirect_stdout(io.StringIO()),
                ):
                    main()
                    expected = base_prompt + ("\n\nExplain step by step." if cot else "")
                    self.tokenizer.encode.assert_called_with(expected)
                    report = save.call_args.args[0]
                    self.assertEqual(report["parameters"]["cot"], cot)
                    self.assertEqual(report["parameters"]["decoding"], "greedy")
                    self.assertEqual(
                        report["parameters"]["prompt_template"],
                        expected.replace(self.row["problem"], "{problem}"),
                    )
                    self.assertEqual(report["records"][0]["prompt"], expected)
                    self.assertNotIn(self.row["solution"], expected)
                    self.assertEqual(generate.call_args.kwargs["max_new_tokens"], 2048)


if __name__ == "__main__":
    unittest.main()
