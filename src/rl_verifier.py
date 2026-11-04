"""Resource-bounded CPU verifier for experimental RL (Linux/Unix). No torch/CUDA."""

from __future__ import annotations
from collections import Counter
from dataclasses import asdict, dataclass
import json
import math
from pathlib import Path
import selectors
import subprocess
import sys
import time

if __package__:
    from .math_types import VerificationStatus
    from .verify_math_500 import VerificationResult, extract_final_candidate, verify_response
else:
    from math_types import VerificationStatus
    from verify_math_500 import VerificationResult, extract_final_candidate, verify_response


@dataclass(frozen=True)
class BoundedVerificationResult(VerificationResult):
    verification_status: VerificationStatus = "ok"


class BoundedVerifier:
    def __init__(
        self,
        output_dir: str | Path | None = None,
        *,
        timeout_seconds: float = 5.0,
        memory_mib: int = 512,
    ) -> None:
        if not math.isfinite(timeout_seconds) or timeout_seconds <= 0 or memory_mib < 128:
            raise ValueError("Verifier requires positive timeout and at least 128 MiB")
        self.timeout_seconds = timeout_seconds
        self.memory_mib = memory_mib
        self.output_dir = Path(output_dir) if output_dir is not None else None
        self.worker: subprocess.Popen[str] | None = None
        self.failures = Counter()

    def close(self) -> None:
        if self.worker is not None:
            if self.worker.poll() is None:
                self.worker.kill()
            self.worker.wait(timeout=5)
            self.worker.stdin.close()
            self.worker.stdout.close()
            self.worker = None

    def __call__(
        self, generated_text: str, expected_answer: str, *, require_boxed: bool = False
    ) -> BoundedVerificationResult:
        if not isinstance(expected_answer, str) or not expected_answer.strip():
            raise ValueError("expected_answer must be a nonempty string")
        if not isinstance(generated_text, str):
            raise TypeError("generated_text must be a string")
        if self.worker is None or self.worker.poll() is not None:
            self.close()
            self.worker = subprocess.Popen(
                [sys.executable, str(Path(__file__).resolve()), str(self.memory_mib)],
                stdin=subprocess.PIPE,
                stdout=subprocess.PIPE,
                text=True,
                encoding="utf-8",
                bufsize=1,
            )
        request = dict(
            generated_text=generated_text,
            expected_answer=expected_answer,
            require_boxed=require_boxed,
        )
        start = time.monotonic()
        try:
            self.worker.stdin.write(json.dumps(request) + "\n")
            self.worker.stdin.flush()
            with selectors.DefaultSelector() as selector:
                selector.register(self.worker.stdout, selectors.EVENT_READ)
                if not selector.select(max(0.0, self.timeout_seconds - (time.monotonic() - start))):
                    raise TimeoutError
                reply = json.loads(self.worker.stdout.readline())
        except TimeoutError:
            reply = {"verification_status": "timeout"}
        except (BrokenPipeError, OSError, json.JSONDecodeError):
            reply = {"verification_status": "worker_error"}
        except BaseException:
            self.close()
            raise
        status = reply["verification_status"]
        if status == "ok":
            return BoundedVerificationResult(**reply)
        self.close()
        self.failures[status] += 1
        if self.output_dir is not None:
            with (self.output_dir / "verification_failures.jsonl").open("a") as log:
                log.write(
                    json.dumps(
                        {
                            **request,
                            "verification_status": status,
                            "seconds": time.monotonic() - start,
                        },
                        ensure_ascii=False,
                    )
                    + "\n"
                )
        extracted = extract_final_candidate(
            generated_text, fallback=None if require_boxed else "number_then_full"
        )
        return BoundedVerificationResult(
            extracted=extracted, correct=False, verification_status=status
        )


def run_verifier_worker(memory_mib: int) -> None:
    import resource

    limit = memory_mib * 1024**2
    resource.setrlimit(resource.RLIMIT_AS, (limit, limit))
    for line in sys.stdin:
        try:
            result = verify_response(**json.loads(line))
            reply = {**asdict(result), "verification_status": "ok"}
        except MemoryError:
            reply = {"verification_status": "memory_limit"}
        except RecursionError:
            reply = {"verification_status": "recursion_limit"}
        print(json.dumps(reply), flush=True)
        if reply["verification_status"] != "ok":
            return


if __name__ == "__main__":
    run_verifier_worker(int(sys.argv[1]))
