"""Linux RSS monitoring in a separate process, even while Python holds the GIL."""

from __future__ import annotations
import json
import faulthandler
import os
from pathlib import Path
import signal
import subprocess
import sys
import time
from typing import TypedDict


class MemoryStats(TypedDict):
    rss_gib: float
    peak_rss_gib: float
    virtual_gib: float


def read_process_memory(pid: int | None = None) -> MemoryStats:
    status = Path(f"/proc/{pid or os.getpid()}/status").read_text()
    fields = {
        line.split(":")[0]: int(line.split()[1]) / 1024**2
        for line in status.splitlines()
        if line.startswith(("VmRSS:", "VmHWM:", "VmSize:"))
    }
    return {
        "rss_gib": fields.get("VmRSS", 0),
        "peak_rss_gib": fields.get("VmHWM", 0),
        "virtual_gib": fields.get("VmSize", 0),
    }


class MemoryMonitor:
    def __init__(self, output_dir: str | Path, limit_gib: float = 0) -> None:
        self.directory = Path(output_dir)
        self.context = {}
        self.trace = (self.directory / "memory_traceback.log").open("a")
        faulthandler.register(signal.SIGUSR1, file=self.trace, all_threads=True)
        self.record_phase("initializing")
        self.worker = subprocess.Popen(
            [
                sys.executable,
                str(Path(__file__).resolve()),
                str(os.getpid()),
                str(self.directory),
                str(limit_gib),
            ]
        )

    def record_phase(self, phase: str, **context) -> None:
        self.context.update(context)
        data = {**self.context, "phase": phase, "time": time.time(), **read_process_memory()}
        tmp = self.directory / "progress.tmp"
        tmp.write_text(json.dumps(data, ensure_ascii=False))
        tmp.replace(self.directory / "progress.json")

    def record_verification_input(self, text: str, answer: str) -> None:
        (self.directory / "verification_input.json").write_text(
            json.dumps(
                {"generated_text": text, "expected_answer": answer, "require_boxed": True},
                ensure_ascii=False,
            )
        )

    def close(self) -> None:
        self.worker.terminate()
        self.worker.wait(timeout=5)
        faulthandler.unregister(signal.SIGUSR1)
        self.trace.close()


def watch(pid: int, directory: str | Path, limit_gib: float) -> None:
    directory = Path(directory)
    exceeded_at = None
    traced_phase = None
    with (directory / "memory.jsonl").open("a", buffering=1) as log:
        while os.getppid() == pid:
            try:
                memory = read_process_memory(pid)
            except FileNotFoundError:
                break
            try:
                context = json.loads((directory / "progress.json").read_text())
            except (FileNotFoundError, json.JSONDecodeError):
                context = {}
            now = time.time()
            row = {
                **context,
                "phase_started_at": context.get("time"),
                "time": now,
                "pid": pid,
                **memory,
            }
            if (
                context.get("phase") == "verification"
                and now - context.get("time", now) > 5
                and traced_phase != context.get("time")
            ):
                traced_phase = context["time"]
                row["event"] = "slow_verification"
                os.kill(pid, signal.SIGUSR1)
            if limit_gib and memory["rss_gib"] > limit_gib and exceeded_at is None:
                exceeded_at = now
                row["event"] = "ram_limit_exceeded"
                (directory / "memory_limit.json").write_text(json.dumps(row))
                print(
                    f"RAM limit exceeded: {memory['rss_gib']:.2f} GiB, phase={context.get('phase')}",
                    file=sys.stderr,
                    flush=True,
                )
                os.kill(pid, signal.SIGUSR1)
                os.kill(pid, signal.SIGINT)
            log.write(json.dumps(row) + "\n")
            if exceeded_at is not None and now - exceeded_at > 5:
                os.kill(pid, signal.SIGKILL)
                break
            time.sleep(1)


if __name__ == "__main__":
    watch(int(sys.argv[1]), sys.argv[2], float(sys.argv[3]))
