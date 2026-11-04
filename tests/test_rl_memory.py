"""The RSS watchdog must remain responsive independently of the training process."""

import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest


class MemoryMonitorTests(unittest.TestCase):
    def test_phase_and_rss_are_saved(self):
        code = """
import sys, time
from src.rl_memory import MemoryMonitor
m = MemoryMonitor(sys.argv[1])
try:
    m.record_phase("verification", unique_id=123, rollout_index=2)
    m.record_verification_input("answer", "gold")
    allocation = bytearray(20 * 1024**2)
    time.sleep(1.3)
finally:
    m.close()
"""
        with tempfile.TemporaryDirectory() as directory:
            subprocess.run([sys.executable, "-c", code, directory], check=True, timeout=10)
            p = Path(directory)
            progress = json.loads((p / "progress.json").read_text())
            samples = [json.loads(line) for line in (p / "memory.jsonl").read_text().splitlines()]
            self.assertEqual(progress["phase"], "verification")
            self.assertEqual(progress["rollout_index"], 2)
            self.assertTrue(any(s["rss_gib"] > 0.02 for s in samples))
            self.assertTrue(all(s["pid"] > 0 for s in samples))
            self.assertEqual(
                json.loads((p / "verification_input.json").read_text())["generated_text"], "answer"
            )

    def test_limit_interrupts_child_and_keeps_evidence(self):
        code = """
import sys, time
from src.rl_memory import MemoryMonitor
m = MemoryMonitor(sys.argv[1], limit_gib=.001)
try:
    m.record_phase("probe")
    time.sleep(10)
except KeyboardInterrupt:
    pass
finally:
    m.close()
"""
        with tempfile.TemporaryDirectory() as directory:
            subprocess.run(
                [sys.executable, "-c", code, directory],
                check=True,
                timeout=10,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
            )
            event = json.loads((Path(directory) / "memory_limit.json").read_text())
            self.assertEqual(event["event"], "ram_limit_exceeded")
            self.assertGreater(event["rss_gib"], 0.001)
