"""Real subprocess limits, worker reuse and recovery after bad generated answers."""

import json
import os
from pathlib import Path
import signal
import tempfile
import time
import unittest

from src.rl_verifier import BoundedVerifier
from src.verify_math_500 import verify_response


class BoundedVerifierTests(unittest.TestCase):
    def test_normal_answers_match_and_reuse_worker(self):
        verifier = BoundedVerifier()
        try:
            pid = None
            for text, answer, boxed in [
                (r"\boxed{1/2}", "0.5", True),
                (r"\boxed{\pi/2}", r"\frac{\pi}{2}", True),
                ("The answer is 42", "42", False),
                (r"\boxed{3}", "2", True),
            ]:
                actual = verifier(text, expected_answer=answer, require_boxed=boxed)
                expected = verify_response(text, expected_answer=answer, require_boxed=boxed)
                self.assertEqual(
                    (actual.extracted, actual.correct), (expected.extracted, expected.correct)
                )
                self.assertEqual(actual.verification_status, "ok")
                if pid is not None:
                    self.assertEqual(pid, verifier.worker.pid)
                pid = verifier.worker.pid
        finally:
            verifier.close()

    def test_original_power_tower_is_bounded_and_next_answer_works(self):
        with tempfile.TemporaryDirectory() as directory:
            verifier = BoundedVerifier(directory, timeout_seconds=5, memory_mib=128)
            try:
                start = time.monotonic()
                result = verifier(
                    r"\boxed{2^{2^{1026}-1}}", expected_answer="32", require_boxed=True
                )
                self.assertEqual(result.verification_status, "memory_limit")
                self.assertEqual(result.reward, 0)
                self.assertLess(time.monotonic() - start, 6)
                self.assertIsNone(verifier.worker)
                self.assertTrue(
                    verifier(r"\boxed{32}", expected_answer="32", require_boxed=True).correct
                )
                failure = json.loads((Path(directory) / "verification_failures.jsonl").read_text())
                self.assertEqual(failure["verification_status"], "memory_limit")
                self.assertEqual(verifier.failures["memory_limit"], 1)
            finally:
                verifier.close()

    def test_unresponsive_worker_is_killed_on_timeout_and_restarted(self):
        verifier = BoundedVerifier()
        try:
            self.assertTrue(verifier(r"\boxed{2}", expected_answer="2", require_boxed=True).correct)
            old = verifier.worker
            os.kill(old.pid, signal.SIGSTOP)
            verifier.timeout_seconds = 0.1
            result = verifier(r"\boxed{3}", expected_answer="3", require_boxed=True)
            self.assertEqual(result.verification_status, "timeout")
            self.assertEqual(old.returncode, -signal.SIGKILL)
            self.assertEqual(result.reward, 0)
            verifier.timeout_seconds = 5
            self.assertTrue(verifier(r"\boxed{3}", expected_answer="3", require_boxed=True).correct)
        finally:
            verifier.close()
