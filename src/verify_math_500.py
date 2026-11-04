# Copyright (c) Sebastian Raschka
# SPDX-License-Identifier: Apache-2.0
# Prompt and verifier adapted from the book's ch03.py:
# https://github.com/rasbt/reasoning-from-scratch/blob/
# a788466dc85cfe8617b6c0b809ed4ab9084485de/reasoning_from_scratch/ch03.py
# License: ../licenses/reasoning-from-scratch-LICENSE
# Local additions: reusable result types, RL reward helper, evaluation with an
# existing model, local dataset loading, generation metadata, restricted symbolic
# parsing, and CLI examples.

r"""Verify mathematical answers and evaluate an existing model on MATH-500.

Алгоритм обработки данных:
1. render_prompt: оборачиваем problem в текстовый промпт с просьбой выдать
   итог в \boxed{ANSWER}; эталонные answer и solution модели не передаём.
2. extract_final_candidate: извлекаем последний непустой \boxed{...}, учитывая
   вложенные скобки. Если извлечение не удалось, берём последнее число
   (включая дробь); если чисел нет — весь текст ответа.
3. normalize_text: очищаем разметку и приводим поддерживаемые записи LaTeX
   к выражениям: \frac{2}{3} -> (2)/(3), \sqrt{4} -> sqrt(4), x^2 -> x**2.
   Нормализация применяется и к кандидату, и к эталонному ответу.
4. split_into_parts: простые кортежи/списки сравниваем покомпонентно,
   сохраняя порядок; число компонентов должно совпадать.
5. equality_check: сначала сравниваем строки, иначе разбираем выражения
   через SymPy с ограниченным математическим синтаксисом и проверяем
   simplify(эталон - кандидат) == 0. Например, 2/3 и 4/6 эквивалентны.
6. grade_answer / verify_response: возвращаем правильность и награду 0/1;
   evaluate_math500 считает долю правильных ответов и собирает результаты.

Проверяется только итог, а не ход рассуждений. Парсер эвристический:
последнее число не обязательно является ответом, поддержаны не все формы
математической записи. EOS или лимит токенов сами по себе не определяют оценку.

For RL, call verify_response(text, answer, require_boxed=True); no model
or inference is needed to compute the binary correctness reward.
For evaluation, pass a model and tokenizer to evaluate_math500().
Run a small evaluation: uv run python -m src.verify_math_500 --limit 10
Book's zero-shot CoT: uv run python -m src.verify_math_500 --cot --limit 500
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Callable, Protocol

import argparse
from collections import Counter
from contextlib import nullcontext
from dataclasses import asdict, dataclass
from datetime import datetime
from importlib.metadata import version
import json
from pathlib import Path
import platform
import re
import sys
import time
from tokenize import TokenError

from sympy import simplify
import sympy
from sympy.parsing import sympy_parser as spp
from sympy.core.sympify import SympifyError
from sympy.polys.polyerrors import PolynomialError


if __package__:
    from .math_types import MathExample, EvaluationRecord, Tokenizer, JsonObject
else:
    from math_types import MathExample, EvaluationRecord, Tokenizer, JsonObject

if TYPE_CHECKING:
    if __package__:
        from .qwen3_06b import Qwen3Model
    else:
        from qwen3_06b import Qwen3Model


DEFAULT_DATASET_PATH = Path(__file__).resolve().parents[1] / "assets" / "math500_test.json"
REPORTS_DIR = Path(__file__).resolve().parents[1] / "reports"


RE_NUMBER = re.compile(r"-?(?:\d+/\d+|\d+(?:\.\d+)?(?:[eE][+-]?\d+)?)")

LATEX_FIXES = [  # Latex formatting to be replaced
    (r"\\left\s*", ""),
    (r"\\right\s*", ""),
    (r"\\,|\\!|\\;|\\:", ""),
    (r"\\cdot", "*"),
    (r"\u00B7|\u00D7", "*"),
    (r"\\\^\\circ", ""),
    (r"\\dfrac", r"\\frac"),
    (r"\\tfrac", r"\\frac"),
    (r"°", ""),
]

RE_SPECIAL = re.compile(r"<\|[^>]+?\|>")  # strip chat special tokens like <|assistant|>
SUPERSCRIPT_MAP = {
    "⁰": "0",
    "¹": "1",
    "²": "2",
    "³": "3",
    "⁴": "4",
    "⁵": "5",
    "⁶": "6",
    "⁷": "7",
    "⁸": "8",
    "⁹": "9",
    "⁺": "+",
    "⁻": "-",
    "⁽": "(",
    "⁾": ")",
}


def get_last_boxed(text: str) -> str | None:
    # Find the last occurrence of "\boxed"
    boxed_start_idx = text.rfind(r"\boxed")
    if boxed_start_idx == -1:
        return None

    # Get position after "\boxed"
    current_idx = boxed_start_idx + len(r"\boxed")

    # Skip any whitespace after "\boxed"
    while current_idx < len(text) and text[current_idx].isspace():
        current_idx += 1

    # Expect an opening brace "{"
    if current_idx >= len(text) or text[current_idx] != "{":
        return None

    # Parse the braces with nesting
    current_idx += 1
    brace_depth = 1
    content_start_idx = current_idx

    while current_idx < len(text) and brace_depth > 0:
        char = text[current_idx]
        if char == "{":
            brace_depth += 1
        elif char == "}":
            brace_depth -= 1
        current_idx += 1

    # Account for unbalanced braces
    if brace_depth != 0:
        return None

    # Extract content inside the outermost braces
    return text[content_start_idx : current_idx - 1]


def extract_final_candidate(text: str, fallback: str | None = "number_then_full") -> str:
    # Default return value if nothing matches
    result = ""

    if text:
        # Prefer the last boxed expression if present
        boxed = get_last_boxed(text.strip())
        if boxed:
            result = boxed.strip().strip("$ ")

        # If no boxed expression, try fallback
        elif fallback in ("number_then_full", "number_only"):
            m = RE_NUMBER.findall(text)
            if m:
                # Use last number
                result = m[-1]
            elif fallback == "number_then_full":
                # Else return full text if no number found
                result = text
    return result


def normalize_text(text: str) -> str:
    if not text:
        return ""
    text = RE_SPECIAL.sub("", text).strip()

    # Strip leading multiple-choice labels
    # E.g., like "c. 3" -> 3, or "b: 2" -> 2
    match = re.match(r"^[A-Za-z]\s*[.:]\s*(.+)$", text)
    if match:
        text = match.group(1)

    # Remove angle-degree markers
    text = re.sub(r"\^\s*\{\s*\\circ\s*\}", "", text)  # ^{\circ}
    text = re.sub(r"\^\s*\\circ", "", text)  # ^\circ
    text = text.replace("°", "")  # Unicode degree

    # unwrap \text{...} if the whole string is wrapped
    match = re.match(r"^\\text\{(?P<x>.+?)\}$", text)
    if match:
        text = match.group("x")

    # strip inline/display math wrappers \( \) \[ \]
    text = re.sub(r"\\\(|\\\)|\\\[|\\\]", "", text)

    # light LaTeX canonicalization
    for pat, rep in LATEX_FIXES:
        text = re.sub(pat, rep, text)

    # SymPy's expression parser expects pi, not the LaTeX command.
    # Parentheses preserve implicit multiplication in expressions like 2\pi.
    text = re.sub(r"\\pi(?![A-Za-z])", "(pi)", text)

    # convert unicode superscripts into exponent form (e.g., 2² -> 2**2)
    def convert_superscripts(s: str, base: str | None = None) -> str:
        converted = "".join(SUPERSCRIPT_MAP[ch] if ch in SUPERSCRIPT_MAP else ch for ch in s)
        if base is None:
            return converted
        return f"{base}**{converted}"

    text = re.sub(
        r"([0-9A-Za-z\)\]\}])([⁰¹²³⁴⁵⁶⁷⁸⁹⁺⁻]+)",
        lambda m: convert_superscripts(m.group(2), base=m.group(1)),
        text,
    )
    text = convert_superscripts(text)

    # numbers/roots
    text = text.replace("\\%", "%").replace("$", "").replace("%", "")
    text = re.sub(
        r"\\sqrt\s*\{([^}]*)\}",
        lambda match: f"sqrt({match.group(1)})",
        text,
    )
    text = re.sub(
        r"\\sqrt\s+([^\\\s{}]+)",
        lambda match: f"sqrt({match.group(1)})",
        text,
    )

    # fractions
    text = re.sub(
        r"\\frac\s*\{([^{}]+)\}\s*\{([^{}]+)\}",
        lambda match: f"({match.group(1)})/({match.group(2)})",
        text,
    )
    text = re.sub(
        r"\\frac\s+([^\s{}]+)\s+([^\s{}]+)",
        lambda match: f"({match.group(1)})/({match.group(2)})",
        text,
    )

    # exponent and mixed numbers
    text = text.replace("^", "**")
    text = re.sub(
        r"(?<=\d)\s+(\d+/\d+)",
        lambda match: "+" + match.group(1),
        text,
    )

    # 1,234 -> 1234
    text = re.sub(
        r"(?<=\d),(?=\d\d\d(\D|$))",
        "",
        text,
    )

    return text.replace("{", "").replace("}", "").strip().lower()


def sympy_parser(expr: str | None) -> object | None:
    # To avoid crashing on long garbage responses
    # that some badly trained models (chapter 6) may emit
    if expr is None or len(expr) > 2000:
        return None
    # parse_expr evaluates Python internally. Accept only mathematical syntax,
    # without attributes, strings, indexing, or Python builtins.
    if not re.fullmatch(r"[A-Za-z0-9\s+*/().,\-]+", expr) or re.search(
        r"(?<!\d)\.(?!\d)|(?<=[A-Za-z)])\.|\.(?=[A-Za-z(])", expr
    ):
        return None
    allowed = {
        name: getattr(sympy, name)
        for name in (
            "Symbol",
            "Integer",
            "Float",
            "Rational",
            "Function",
            "sqrt",
            "sin",
            "cos",
            "tan",
            "log",
            "exp",
            "Abs",
            "pi",
            "E",
        )
    }
    allowed["__builtins__"] = {}
    try:
        return spp.parse_expr(
            expr,
            global_dict=allowed,
            transformations=(
                # Standard transformations like handling parentheses
                *spp.standard_transformations,
                # Allow omitted multiplication symbols (e.g., "2x" -> 2*x")
                spp.implicit_multiplication_application,
            ),
            # Evaluate during parsing so simple constants simplify (e.g., 2+3 -> 5)
            evaluate=True,
        )
    except (
        SympifyError,
        SyntaxError,
        TypeError,
        AttributeError,
        IndexError,
        TokenError,
        ValueError,
        PolynomialError,
        NameError,
        ZeroDivisionError,
        OverflowError,
        RecursionError,
    ):
        return None


def equality_check(expr_gtruth: str, expr_pred: str) -> bool:
    # First, check if the two expressions are exactly the same string
    if expr_gtruth == expr_pred:
        return True

    # Parse both expressions into SymPy objects (returns None if parsing fails)
    gtruth, pred = sympy_parser(expr_gtruth), sympy_parser(expr_pred)

    # If both expressions were parsed successfully, try symbolic comparison
    if gtruth is not None and pred is not None:
        try:
            # If the difference is 0, they are equivalent
            return simplify(gtruth - pred) == 0
        except (SympifyError, TypeError):
            pass

    return False


def split_into_parts(text: str) -> list[str]:
    result = [text]

    if text:
        # Check if text looks like a tuple or list, e.g. "(a, b)" or "[a, b]"
        if len(text) >= 2 and text[0] in "([" and text[-1] in ")]" and "," in text[1:-1]:
            # Split on commas inside brackets and strip whitespace
            items = [p.strip() for p in text[1:-1].split(",")]
            if all(items):
                result = items
    else:
        # If text is empty, return an empty list
        result = []

    return result


def grade_answer(pred_text: str | None, gt_text: str | None) -> bool:
    result = False  # Default outcome if checks fail

    # Only continue if both inputs are non-empty strings
    if pred_text is not None and gt_text is not None:
        gt_parts = split_into_parts(
            normalize_text(gt_text)
        )  # Break ground truth into comparable parts

        pred_parts = split_into_parts(
            normalize_text(pred_text)
        )  # Break prediction into comparable parts

        # Ensure both sides have same number of valid parts
        if gt_parts and pred_parts and len(gt_parts) == len(pred_parts):
            result = all(
                equality_check(gt, pred) for gt, pred in zip(gt_parts, pred_parts)
            )  # Check each part for mathematical equivalence

    return result  # True only if all checks passed


def render_prompt(prompt: str) -> str:
    template = (
        "You are a helpful math assistant.\n"
        "Answer the question and write the final result on a new line as:\n"
        "\\boxed{ANSWER}\n\n"
        f"Question:\n{prompt}\n\nAnswer:"
    )
    return template


def render_cot_prompt(prompt: str) -> str:
    """Append the book's chapter 4 CoT instruction to the standard prompt."""
    return render_prompt(prompt) + "\n\nExplain step by step."


@dataclass(frozen=True)
class VerificationResult:
    extracted: str
    correct: bool

    @property
    def reward(self) -> float:
        """Binary correctness reward for RL; no formatting bonus or penalty."""
        return float(self.correct)


class Verifier(Protocol):
    def __call__(
        self, generated_text: str, expected_answer: str, *, require_boxed: bool = False
    ) -> VerificationResult: ...


def verify_response(
    generated_text: str, expected_answer: str, *, require_boxed: bool = False
) -> VerificationResult:
    """Check an existing response, without generating or loading a model.

    Evaluation preserves last-box / last-number / full-text fallback.
    Set require_boxed=True for the author's strict RL reward (no fallback).
    Empty reference answers are rejected, so they cannot silently become
    negative rewards for the four affected records in the training dataset.
    """
    if not isinstance(expected_answer, str) or not expected_answer.strip():
        raise ValueError("expected_answer must be a nonempty string")
    if not isinstance(generated_text, str):
        raise TypeError("generated_text must be a string")
    extracted = extract_final_candidate(
        generated_text, fallback=None if require_boxed else "number_then_full"
    )
    return VerificationResult(
        extracted=extracted, correct=bool(grade_answer(extracted, expected_answer))
    )


def load_math_examples(path: str | Path = DEFAULT_DATASET_PATH) -> list[MathExample]:
    """Read local train/test examples; never download data or load weights."""
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(
            f"Dataset not found: {path}. Run: uv run src/download_math_dataset.py"
        )
    rows = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(rows, list) or not rows:
        raise ValueError("Expected a nonempty JSON list of problems")
    return rows


def evaluate_problem(
    model: Qwen3Model,
    tokenizer: Tokenizer,
    row: MathExample,
    *,
    max_new_tokens: int = 2048,
    prompt_renderer: Callable[[str], str] = render_prompt,
    verifier: Verifier = verify_response,
) -> EvaluationRecord:
    """Generate and grade one solution; restore train/eval mode afterwards.

    The caller owns the model, its device, weights, and tokenizer. This is a
    greedy evaluation rollout, not the sampling step used to explore during RL.
    prompt_renderer optionally supplies the same prompt used during training.
    """
    if __package__:
        from .qwen3_06b import generate_greedy, synchronize_device
    else:
        from qwen3_06b import generate_greedy, synchronize_device

    if not isinstance(row.get("problem"), str) or not row["problem"].strip():
        raise ValueError("Each row must contain a nonempty problem")
    if not isinstance(row.get("answer"), str) or not row["answer"].strip():
        raise ValueError("Each row must contain a nonempty reference answer")
    prompt = prompt_renderer(row["problem"])
    input_ids = tokenizer.encode(prompt)
    device = next(model.parameters()).device
    was_training = model.training
    try:
        synchronize_device(device)
        start = time.perf_counter()
        output = generate_greedy(
            model,
            input_ids,
            max_new_tokens=max_new_tokens,
            eos_token_id=tokenizer.eos_token_id,
        )
        synchronize_device(device)
        generation_seconds = time.perf_counter() - start
    finally:
        model.train(was_training)
        model.reset_decode_position()

    text = tokenizer.decode(output.token_ids)
    verification = verifier(text, expected_answer=row["answer"])
    return {
        "unique_id": row.get("unique_id"),
        "subject": row.get("subject", row.get("type")),
        "level": row.get("level"),
        "problem": row["problem"],
        "prompt": prompt,
        "gtruth_answer": row["answer"],
        "generated_text": text,
        **asdict(verification),
        "reward": verification.reward,
        "stop_reason": output.stop_reason,
        "prompt_tokens": len(input_ids),
        "generated_tokens": output.generated_tokens,
        "output_tokens": len(output.token_ids),
        "max_new_tokens": max_new_tokens,
        "eos_token_id": tokenizer.eos_token_id,
        "generation_seconds": generation_seconds,
    }


@dataclass
class EvaluationResult:
    num_correct: int
    num_examples: int
    accuracy: float
    records: list[EvaluationRecord]
    elapsed_seconds: float


def evaluate_math500(
    model: Qwen3Model,
    tokenizer: Tokenizer,
    math_data: list[MathExample] | None = None,
    *,
    max_new_tokens: int = 2048,
    out_path: str | Path | None = None,
    verbose: bool = True,
    prompt_renderer: Callable[[str], str] = render_prompt,
    verifier: Verifier = verify_response,
) -> EvaluationResult:
    """Evaluate supplied rows (or the local MATH-500) with an existing model.

    Optionally write one record per line to a new JSONL file. Existing logs are
    not overwritten. Accuracy is in [0, 1]; inspect records for per-task details.
    No optimizer steps are taken, and the model's training mode is restored.
    """
    rows = list(load_math_examples() if math_data is None else math_data)
    if not rows:
        raise ValueError("Cannot evaluate an empty dataset")
    if max_new_tokens < 0:
        raise ValueError("max_new_tokens must be nonnegative")
    # Validate references before spending time on inference or opening a log.
    for row in rows:
        if not isinstance(row, dict) or any(
            not isinstance(row.get(key), str) or not row[key].strip()
            for key in ("problem", "answer")
        ):
            raise ValueError("Each row must have nonempty problem and answer strings")
    destination = Path(out_path) if out_path is not None else None
    if destination is not None:
        destination.parent.mkdir(parents=True, exist_ok=True)
    records = []
    num_correct = 0
    start = time.perf_counter()
    log_context = destination.open("x", encoding="utf-8") if destination else nullcontext()
    with log_context as log:
        for index, row in enumerate(rows, 1):
            record = evaluate_problem(
                model,
                tokenizer,
                row,
                max_new_tokens=max_new_tokens,
                prompt_renderer=prompt_renderer,
                verifier=verifier,
            )
            record["index"] = index
            records.append(record)
            num_correct += int(record["correct"])
            if log is not None:
                log.write(json.dumps(record, ensure_ascii=False) + "\n")
                log.flush()
            if verbose:
                print(
                    f"MATH-500: {index}/{len(rows)} | correct: {num_correct} | "
                    f"stop: {record['stop_reason']}",
                    flush=True,
                )
    result = EvaluationResult(
        num_correct=num_correct,
        num_examples=len(rows),
        accuracy=num_correct / len(rows),
        records=records,
        elapsed_seconds=time.perf_counter() - start,
    )
    if verbose:
        print(f"Accuracy: {result.accuracy:.1%} ({num_correct}/{len(rows)})")
        print(f"Evaluation time: {result.elapsed_seconds:.2f} s")
    return result


def build_report(
    result: EvaluationResult,
    *,
    parameters: JsonObject,
    environment: JsonObject,
    started_at: datetime,
    finished_at: datetime,
    setup_seconds: float,
    total_seconds: float,
) -> JsonObject:
    """Build a JSON-compatible report; accuracy values are fractions in [0, 1]."""
    groups = {}
    for field in ("level", "subject"):
        grouped = {}
        for record in result.records:
            key = str(record.get(field))
            entry = grouped.setdefault(key, {"num_examples": 0, "num_correct": 0})
            entry["num_examples"] += 1
            entry["num_correct"] += int(record["correct"])
        for entry in grouped.values():
            entry["accuracy"] = entry["num_correct"] / entry["num_examples"]
        groups[field] = grouped

    generated_tokens = sum(row["generated_tokens"] for row in result.records)
    generation_seconds = sum(row["generation_seconds"] for row in result.records)
    return {
        "schema_version": 1,
        "status": "completed",
        "started_at": started_at.isoformat(),
        "finished_at": finished_at.isoformat(),
        "parameters": parameters,
        "environment": environment,
        "timing": {
            "setup_seconds": setup_seconds,
            "evaluation_seconds": result.elapsed_seconds,
            "generation_seconds": generation_seconds,
            "total_seconds_excluding_report_write": total_seconds,
        },
        "summary": {
            "num_examples": result.num_examples,
            "num_correct": result.num_correct,
            "num_incorrect": result.num_examples - result.num_correct,
            "accuracy": result.accuracy,
            "accuracy_percent": result.accuracy * 100,
            "stop_reasons": dict(Counter(row["stop_reason"] for row in result.records)),
            "prompt_tokens": sum(row["prompt_tokens"] for row in result.records),
            "generated_tokens_including_eos": generated_tokens,
            "output_tokens_excluding_eos": sum(row["output_tokens"] for row in result.records),
            "average_output_tokens": (
                sum(row["output_tokens"] for row in result.records) / result.num_examples
                if result.num_examples
                else 0.0
            ),
            "generation_tokens_per_second_including_prefill": (
                generated_tokens / generation_seconds if generation_seconds else 0.0
            ),
            "by_level": groups["level"],
            "by_subject": groups["subject"],
        },
        "records": result.records,
    }


def save_report(report: JsonObject, reports_dir: str | Path = REPORTS_DIR) -> Path:
    """Write a dated JSON report without overwriting an earlier run."""
    reports_dir = Path(reports_dir)
    reports_dir.mkdir(parents=True, exist_ok=True)
    started_at = datetime.fromisoformat(report["started_at"])
    stem = f"verify_math_500_{started_at:%Y-%m-%d_%H-%M-%S_%f%z}"
    content = json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False) + "\n"
    suffix = 0
    while True:
        name = stem if suffix == 0 else f"{stem}_{suffix}"
        path = reports_dir / f"{name}.json"
        try:
            with path.open("x", encoding="utf-8") as handle:
                handle.write(content)
            return path
        except FileExistsError:
            suffix += 1


def main() -> None:
    import torch

    if __package__:
        from .qwen3_06b import DEFAULT_WEIGHTS_PATH, load_model
        from .tokenizer import DEFAULT_TOKENIZER_PATH, Qwen3Tokenizer
    else:
        from qwen3_06b import DEFAULT_WEIGHTS_PATH, load_model
        from tokenizer import DEFAULT_TOKENIZER_PATH, Qwen3Tokenizer

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--limit", type=int, default=10, help="First N test problems; use 500 for full evaluation"
    )
    parser.add_argument("--max-new-tokens", type=int, default=2048)
    parser.add_argument(
        "--cot",
        action="store_true",
        help="Append 'Explain step by step.' as in the book; decoding remains greedy",
    )
    parser.add_argument("--device", default=None)
    parser.add_argument("--output", type=Path, default=None, help="New JSONL log path")
    args = parser.parse_args()
    prompt_renderer = render_cot_prompt if args.cot else render_prompt
    started_at = datetime.now().astimezone()
    start = time.perf_counter()
    rows = load_math_examples()
    if not 1 <= args.limit <= len(rows):
        parser.error(f"--limit must be between 1 and {len(rows)}")
    if args.max_new_tokens < 0:
        parser.error("--max-new-tokens must be nonnegative")
    model = load_model(device=args.device)
    tokenizer = Qwen3Tokenizer()
    setup_seconds = time.perf_counter() - start
    result = evaluate_math500(
        model,
        tokenizer,
        math_data=rows[: args.limit],
        max_new_tokens=args.max_new_tokens,
        out_path=args.output,
        prompt_renderer=prompt_renderer,
    )
    total_seconds = time.perf_counter() - start
    finished_at = datetime.now().astimezone()
    device = next(model.parameters()).device
    weights_stat = DEFAULT_WEIGHTS_PATH.stat()
    report = build_report(
        result,
        parameters={
            "argv": sys.argv,
            "model": "Qwen3-0.6B-Base",
            "weights_path": str(DEFAULT_WEIGHTS_PATH),
            "weights_size_bytes": weights_stat.st_size,
            "weights_modified_at": datetime.fromtimestamp(weights_stat.st_mtime)
            .astimezone()
            .isoformat(),
            "tokenizer_path": str(DEFAULT_TOKENIZER_PATH),
            "dataset_path": str(DEFAULT_DATASET_PATH),
            "dataset_size": len(rows),
            "limit": args.limit,
            "selection": "first_n_in_file_order",
            "max_new_tokens": args.max_new_tokens,
            "decoding": "greedy",
            "kv_cache": True,
            "requested_device": args.device or "auto",
            "eos_token_id": tokenizer.eos_token_id,
            "apply_chat_template": tokenizer.apply_chat_template,
            "add_generation_prompt": tokenizer.add_generation_prompt,
            "add_thinking": tokenizer.add_thinking,
            "cot": args.cot,
            "prompt_template": prompt_renderer("{problem}"),
            "answer_extraction_fallback": "number_then_full",
            "verifier": "chapter3_with_restricted_sympy_parser",
            "jsonl_path": str(args.output.resolve()) if args.output else None,
        },
        environment={
            "python": platform.python_version(),
            "platform": platform.platform(),
            "torch": torch.__version__,
            "sympy": sympy.__version__,
            "tokenizers": version("tokenizers"),
            "device": str(device),
            "gpu_name": torch.cuda.get_device_name(device) if device.type == "cuda" else None,
            "cuda_version": torch.version.cuda,
            "dtype": str(next(model.parameters()).dtype),
        },
        started_at=started_at,
        finished_at=finished_at,
        setup_seconds=setup_seconds,
        total_seconds=total_seconds,
    )
    report_path = save_report(report)
    print(f"JSON report: {report_path}")


if __name__ == "__main__":
    main()
