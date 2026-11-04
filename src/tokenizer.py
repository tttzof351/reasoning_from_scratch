from __future__ import annotations
# Copyright (c) Sebastian Raschka
# SPDX-License-Identifier: Apache-2.0
# Base model: https://huggingface.co/Qwen/Qwen3-0.6B-Base
# Qwen3 overview: https://qwen.ai/blog?id=qwen3
# Adapted from Build a Reasoning Model (From Scratch):
# https://github.com/rasbt/reasoning-from-scratch/blob/
# a788466dc85cfe8617b6c0b809ed4ab9084485de/reasoning_from_scratch/qwen3.py
# Local changes: project-relative default path, documentation, missing-file hint,
# runnable usage examples.

from pathlib import Path
import re

from tokenizers import Tokenizer


DEFAULT_TOKENIZER_PATH = Path(__file__).resolve().parents[1] / "assets" / "tokenizer-base.json"


class Qwen3Tokenizer:
    """Qwen3 tokenizer with optional chat formatting from the book.

    By default, loads assets/tokenizer-base.json relative to the project root.
    encode() returns token IDs; decode() preserves special tokens.
    """

    _SPECIALS = [
        "<|endoftext|>",
        "<|im_start|>",
        "<|im_end|>",
        "<|object_ref_start|>",
        "<|object_ref_end|>",
        "<|box_start|>",
        "<|box_end|>",
        "<|quad_start|>",
        "<|quad_end|>",
        "<|vision_start|>",
        "<|vision_end|>",
        "<|vision_pad|>",
        "<|image_pad|>",
        "<|video_pad|>",
    ]
    _SPLIT_RE = re.compile(r"(<\|[^>]+?\|>)")

    def __init__(
        self,
        tokenizer_file_path: str | Path = DEFAULT_TOKENIZER_PATH,
        apply_chat_template: bool = False,
        add_generation_prompt: bool = False,
        add_thinking: bool = False,
    ) -> None:
        self.apply_chat_template = apply_chat_template
        self.add_generation_prompt = add_generation_prompt
        self.add_thinking = add_thinking

        tok_path = Path(tokenizer_file_path)
        if not tok_path.is_file():
            raise FileNotFoundError(
                f"Tokenizer file '{tok_path}' not found. Run: uv run src/download_qwen3_06b_base.py"
            )

        self._tok = Tokenizer.from_file(str(tok_path))
        self._special_to_id = {t: self._tok.token_to_id(t) for t in self._SPECIALS}

        self.pad_token = "<|endoftext|>"
        self.pad_token_id = self._special_to_id.get(self.pad_token)

        # Match HF behavior: chat model → <|im_end|>, base model → <|endoftext|>
        fname = tok_path.name.lower()
        if "base" in fname and "reasoning" not in fname:
            self.eos_token = "<|endoftext|>"
        else:
            self.eos_token = "<|im_end|>"
        self.eos_token_id = self._special_to_id.get(self.eos_token)

    def encode(self, prompt: str, chat_wrapped: bool | None = None) -> list[int]:
        if chat_wrapped is None:
            chat_wrapped = self.apply_chat_template

        stripped = prompt.strip()
        if stripped in self._special_to_id and "\n" not in stripped:
            return [self._special_to_id[stripped]]

        if chat_wrapped:
            prompt = self._wrap_chat(prompt)

        ids = []
        for part in filter(None, self._SPLIT_RE.split(prompt)):
            if part in self._special_to_id:
                ids.append(self._special_to_id[part])
            else:
                ids.extend(self._tok.encode(part).ids)
        return ids

    def decode(self, token_ids: list[int]) -> str:
        return self._tok.decode(token_ids, skip_special_tokens=False)

    def _wrap_chat(self, user_msg: str) -> str:
        s = f"<|im_start|>user\n{user_msg}<|im_end|>\n"
        if self.add_generation_prompt:
            s += "<|im_start|>assistant"
            if self.add_thinking:
                s += "\n"  # insert no <think> tag, just a new line
            else:
                s += "\n<think>\n\n</think>\n\n"
        return s


if __name__ == "__main__":
    # Run from the project root: uv run src/tokenizer.py
    # Or run as a module: uv run python -m src.tokenizer
    tokenizer = Qwen3Tokenizer()
    print(f"Tokenizer: {DEFAULT_TOKENIZER_PATH}")

    # Encode text into token IDs and decode it back into text.
    for text in ("Hello, world!", "Привет, мир!", "Compute 1/2 + 1/6."):
        token_ids = tokenizer.encode(text)
        decoded = tokenizer.decode(token_ids)
        print(f"\nText: {text!r}")
        print(f"Token IDs ({len(token_ids)} tokens): {token_ids}")
        print(f"Decoded: {decoded!r}")
        print(f"Matches original: {decoded == text}")

    # Special tokens are preserved when decoding.
    eos_ids = tokenizer.encode(tokenizer.eos_token)
    print(f"\nEOS: {tokenizer.eos_token!r} -> {eos_ids}")
    print(f"Decoded EOS: {tokenizer.decode(eos_ids)!r}")
    print(f"PAD: {tokenizer.pad_token!r} -> {tokenizer.pad_token_id}")

    # The author's _wrap_chat uses <think> and </think> for reasoning,
    # and <|im_start|> / <|im_end|> to delimit chat messages.
    # These are intentionally not added to _SPECIALS: the JSON tokenizer
    # determines whether a thinking marker is one token or several tokens.
    print("\nThinking markers and chat delimiters (base tokenizer):")
    for marker in ("<think>", "</think>", "<|im_start|>", "<|im_end|>"):
        marker_ids = tokenizer.encode(marker)
        print(f"{marker!r} -> {marker_ids} ({len(marker_ids)} tokens)")
        print(f"Decoded: {tokenizer.decode(marker_ids)!r}")

    # A hand-written example of a response, not output generated by a model.
    reasoning_text = "<think>1/2 = 3/6, so 3/6 + 1/6 = 4/6 = 2/3.</think>\n\n2/3"
    reasoning_ids = tokenizer.encode(reasoning_text)
    print("\nExample response with thinking:")
    print(f"Token IDs: {reasoning_ids}")
    print(tokenizer.decode(reasoning_ids))

    # Reproduce the author's two prompt formats using the available tokenizer.
    # Formatting alone does not turn the Base model into a reasoning model.
    for thinking in (True, False):
        chat_tokenizer = Qwen3Tokenizer(
            apply_chat_template=True,
            add_generation_prompt=True,
            add_thinking=thinking,
        )
        prompt_ids = chat_tokenizer.encode("Compute 1/2 + 1/6.")
        prompt_text = chat_tokenizer.decode(prompt_ids)
        print(f"\nChat prompt with add_thinking={thinking}:")
        print(repr(prompt_text))
        if thinking:
            print("Ends with 'assistant\\n'; the author does not insert <think> here.")
        else:
            print("Appends an empty <think>...</think> block before the answer.")
