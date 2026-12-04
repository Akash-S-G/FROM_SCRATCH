"""Tier-1 per-token C++20 compiler logit guard (<1 ms on CPU).

Maintains:
1. Control-token phase tracking (<|code|> enables C++20 guard; <|design|>/<|deps|>/<|plan|> disables it).
2. Incremental delimiter/string/comment state for syntax masking M_syntax(s_t).
3. In-memory SymbolTrie synced from Tier-2 Clang checkpoints for symbol/type logit bias B_symbol(s_t).
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Iterable, Mapping

import torch


@dataclass
class SymbolTrie:
    """Prefix trie over in-scope C++20 identifiers synced from Clang."""

    symbols: set[str] = field(default_factory=set)

    def update(self, names: Iterable[str]) -> None:
        self.symbols = {n for n in names if n and n.isidentifier()}

    def matching_continuations(self, ident_prefix: str) -> list[str]:
        if not ident_prefix:
            return []
        return [s[len(ident_prefix) :] for s in self.symbols if s.startswith(ident_prefix) and len(s) > len(ident_prefix)]


class Tier1CompilerGuard:
    """Fast per-token syntax mask + symbol-trie bias for CPU autoregressive decoding."""

    def __init__(
        self,
        id_to_token: Mapping[int, str],
        vocab_size: int,
        alpha: float = 2.0,
        mask_penalty: float = -1e9,
    ) -> None:
        self.id_to_token = dict(id_to_token)
        self.vocab_size = vocab_size
        self.alpha = alpha
        self.mask_penalty = mask_penalty

        # Precompute token categories for O(1) masking
        self.close_brace_ids = [tid for tid, tok in self.id_to_token.items() if "}" in tok]
        self.close_paren_ids = [tid for tid, tok in self.id_to_token.items() if ")" in tok]
        self.close_bracket_ids = [tid for tid, tok in self.id_to_token.items() if "]" in tok]

        self.in_code_phase = False
        self.brace_depth = 0
        self.paren_depth = 0
        self.bracket_depth = 0
        self.in_string = False
        self.in_line_comment = False
        self.escaped = False
        self.current_ident_prefix = ""
        self.code_tokens_since_ckpt = 0
        self.trie = SymbolTrie()

    def sync_symbols(self, names: Iterable[str]) -> None:
        self.trie.update(names)

    def step_token_text(self, token_text: str) -> bool:
        """Advance state with decoded token text. Returns True if a Tier-2 checkpoint is hit."""
        if token_text in (
            "<|domain_model|>",
            "<|oop_arch|>",
            "<|deps_build|>",
            "<|design|>",
            "<|deps|>",
            "<|interfaces|>",
            "<|plan|>",
            "<|task|>",
            "<|constraints|>",
            "<|gather|>",
            "<|retrieve|>",
        ):
            self.in_code_phase = False
            self.current_ident_prefix = ""
            return False
        if token_text in ("<|code|>", "<|headers|>", "<|impl|>", "<|tests_verify|>"):
            self.in_code_phase = True
            self.current_ident_prefix = ""
            self.code_tokens_since_ckpt = 0
            return False
        if token_text in ("<|file_end|>", "<|verify|>"):
            self.in_code_phase = False
            self.current_ident_prefix = ""
            return True

        if not self.in_code_phase:
            return False

        self.code_tokens_since_ckpt += 1
        hit_checkpoint = False

        for ch in token_text:
            if self.in_line_comment:
                if ch == "\n":
                    self.in_line_comment = False
                continue
            if self.in_string:
                if self.escaped:
                    self.escaped = False
                elif ch == "\\":
                    self.escaped = True
                elif ch == '"':
                    self.in_string = False
                continue

            if ch == '"':
                self.in_string = True
                self.current_ident_prefix = ""
            elif ch == "{":
                self.brace_depth += 1
                hit_checkpoint = True
                self.current_ident_prefix = ""
            elif ch == "}":
                self.brace_depth = max(0, self.brace_depth - 1)
                hit_checkpoint = True
                self.current_ident_prefix = ""
            elif ch == "(":
                self.paren_depth += 1
                self.current_ident_prefix = ""
            elif ch == ")":
                self.paren_depth = max(0, self.paren_depth - 1)
                self.current_ident_prefix = ""
            elif ch == "[":
                self.bracket_depth += 1
                self.current_ident_prefix = ""
            elif ch == "]":
                self.bracket_depth = max(0, self.bracket_depth - 1)
                self.current_ident_prefix = ""
            elif ch == ";":
                hit_checkpoint = True
                self.current_ident_prefix = ""
            elif ch.isalnum() or ch == "_":
                self.current_ident_prefix += ch
            else:
                self.current_ident_prefix = ""

        if "//" in token_text:
            self.in_line_comment = True
        if "#include" in token_text:
            hit_checkpoint = True
        if self.code_tokens_since_ckpt >= 32:
            hit_checkpoint = True

        if hit_checkpoint:
            self.code_tokens_since_ckpt = 0
        return hit_checkpoint

    def apply_logit_guard(self, logits: torch.Tensor) -> torch.Tensor:
        """Apply M_syntax(s_t) + alpha * B_symbol(s_t) to [V] or [1, V] logits."""
        if not self.in_code_phase:
            return logits

        out = logits.clone()
        squeeze = False
        if out.dim() == 1:
            out = out.unsqueeze(0)
            squeeze = True

        if not self.in_string and not self.in_line_comment:
            if self.brace_depth == 0 and self.close_brace_ids:
                out[:, self.close_brace_ids] += self.mask_penalty
            if self.paren_depth == 0 and self.close_paren_ids:
                out[:, self.close_paren_ids] += self.mask_penalty
            if self.bracket_depth == 0 and self.close_bracket_ids:
                out[:, self.close_bracket_ids] += self.mask_penalty

            # Boost tokens that complete an active in-scope symbol prefix
            if self.current_ident_prefix and self.alpha != 0.0:
                conts = self.trie.matching_continuations(self.current_ident_prefix)
                if conts:
                    for tid, tok in self.id_to_token.items():
                        if tok and any(c.startswith(tok) for c in conts):
                            out[:, tid] += self.alpha

        return out.squeeze(0) if squeeze else out
