"""Reference configurations, CLI examples and lightweight verifier imports."""

import contextlib
import io
import json
from pathlib import Path
import re
import shlex
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

from src import download_math_dataset as datasets
from src import train_rl_simple as simple, train_rl_advance as advance, train_rl_exp as exp

ROOT = Path(__file__).resolve().parents[1]


class ReferenceContractTests(unittest.TestCase):
    def test_documented_commands_match_reference_configs(self):
        modules = {
            "src.train_rl_simple": (simple, "reference_simple"),
            "src.train_rl_advance": (advance, "reference_advance"),
            "src.train_rl_exp": (exp, "grpo_scaled_2026-10-29"),
        }
        commands = re.findall(
            r"```bash\n(.*?)```", (ROOT / "docs/out_experiments.md").read_text(), re.S
        )
        checked = []
        for command in commands:
            argv = shlex.split(command.replace("\\\n", " "))
            if "-m" not in argv:
                continue
            name = argv[argv.index("-m") + 1]
            if name not in modules:
                continue
            module, artifact = modules[name]
            args = module.build_parser().parse_args(argv[argv.index("-m") + 2 :])
            config = module.TrainConfig(
                **{key: getattr(args, key) for key in module.TrainConfig.__dataclass_fields__}
            )
            config.validate()
            reference = json.loads((ROOT / "docs/artifacts" / artifact / "report.json").read_text())
            expected = reference["config"]
            if module is exp:
                expected = {
                    **expected,
                    "loss_normalization": "response",
                    "advantage_normalization": "std",
                }
            self.assertEqual(config.to_report(), expected)
            checked.append(name)
        self.assertEqual(set(checked), set(modules))

    def test_removed_modes_are_rejected_explicitly(self):
        for module in (simple, advance, exp):
            for args in (
                ["--chat-template"],
                ["--skip-zero-advantage-updates"],
                ["--eval-limit", "10"],
            ):
                with (
                    self.subTest(module=module.__name__, args=args),
                    contextlib.redirect_stderr(io.StringIO()),
                ):
                    with self.assertRaises(SystemExit):
                        module.build_parser().parse_args(args)
        for args in (
            ["--ratio-level", "sequence"],
            ["--loss-normalization", "fixed"],
            ["--advantage-normalization", "center"],
            ["--compile-logprobs"],
            ["--lr-schedule", "constant"],
            ["--ram-limit-gib", "8"],
        ):
            with self.subTest(args=args), contextlib.redirect_stderr(io.StringIO()):
                with self.assertRaises(SystemExit):
                    exp.build_parser().parse_args(args)

    def test_verifier_import_does_not_load_torch(self):
        subprocess.run(
            [
                sys.executable,
                "-c",
                "import sys; import src.rl_verifier; assert 'torch' not in sys.modules",
            ],
            cwd=ROOT,
            check=True,
            timeout=10,
        )

    def test_base_tokenizer_call_matches_previous_flags(self):
        from src.tokenizer import DEFAULT_TOKENIZER_PATH, Qwen3Tokenizer

        if not DEFAULT_TOKENIZER_PATH.exists():
            self.skipTest("Local tokenizer is not downloaded")
        previous = Qwen3Tokenizer(
            apply_chat_template=False,
            add_generation_prompt=False,
            add_thinking=False,
        )
        current = Qwen3Tokenizer()
        for prompt in (
            "Question: 1+1?\nAnswer:",
            "<think>1+1=2</think>\\boxed{2}",
            "Столица России?",
        ):
            self.assertEqual(previous.encode(prompt), current.encode(prompt))
        self.assertEqual(previous.eos_token_id, current.eos_token_id)


class DatasetSourceTests(unittest.TestCase):
    def test_cache_force_and_fallback_preserve_rows(self):
        row = {
            "problem": "1+1?",
            "answer": "2",
            "solution": "1+1=2",
            "level": "Level 1",
            "type": "Algebra",
            "unique_id": 123,
        }
        source = datasets.DatasetSource(expected_count=1, urls=("primary", "backup"))
        with (
            tempfile.TemporaryDirectory() as directory,
            patch.object(datasets, "ASSETS_DIR", Path(directory)),
        ):
            path = Path(directory) / "math.json"
            path.write_text(json.dumps([row]))
            with (
                patch.object(datasets, "urlopen") as download,
                contextlib.redirect_stdout(io.StringIO()),
            ):
                self.assertEqual(datasets.load_or_download("math.json", source=source), [row])
                download.assert_not_called()
            response = io.BytesIO(json.dumps([row]).encode())
            with (
                patch.object(
                    datasets, "urlopen", side_effect=[OSError("offline"), response]
                ) as download,
                contextlib.redirect_stdout(io.StringIO()),
                contextlib.redirect_stderr(io.StringIO()),
            ):
                actual = datasets.load_or_download("math.json", source=source, force=True)
            self.assertEqual(actual, [row])
            self.assertEqual(json.loads(path.read_text()), [row])
            self.assertEqual(
                [call.args[0] for call in download.call_args_list], ["primary", "backup"]
            )
            self.assertFalse(path.with_suffix(".json.part").exists())
