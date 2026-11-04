"""Dataset and evaluation records. No Torch imports: shared with the CPU verifier."""

from typing import Any, Literal, NotRequired, Protocol, TypedDict

StopReason = Literal["eos", "max_new_tokens"]
VerificationStatus = Literal["ok", "timeout", "worker_error", "memory_limit", "recursion_limit"]


class MathExample(TypedDict):
    problem: str
    answer: str
    solution: NotRequired[str]
    unique_id: NotRequired[str | int]
    level: NotRequired[str | int]
    subject: NotRequired[str]
    type: NotRequired[str]


class Tokenizer(Protocol):
    eos_token_id: int | None

    def encode(self, prompt: str) -> list[int]: ...
    def decode(self, token_ids: list[int]) -> str: ...


class EvaluationRecord(TypedDict):
    unique_id: str | int | None
    subject: str | None
    level: str | int | None
    problem: str
    prompt: str
    gtruth_answer: str
    generated_text: str
    extracted: str
    correct: bool
    reward: float
    verification_status: NotRequired[VerificationStatus]
    stop_reason: StopReason
    prompt_tokens: int
    generated_tokens: int
    output_tokens: int
    max_new_tokens: int
    eos_token_id: int | None
    generation_seconds: float
    index: NotRequired[int]


# CLI metadata and report envelopes contain heterogeneous JSON values.
JsonObject = dict[str, Any]
