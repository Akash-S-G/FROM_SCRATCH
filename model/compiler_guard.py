"""Two-tier compiler guard unifying Tier-1 per-token masking and Tier-2 Clang refresh."""

from __future__ import annotations

import time
from typing import Any, Callable, Mapping, Optional

import torch

from tier1_guard import SymbolTrie, Tier1CompilerGuard


class TwoTierCompilerGuard:
    """Two-tier decode-time compiler engine for CPU inference.

    - Tier 1 (every code token, target <1 ms): incremental C++20 lexer/delimiter mask + SymbolTrie bias.
    - Tier 2 (checkpoints: ';', '{', '}', '#include', or every 32 tokens): persistent Clang refresh.
    """

    def __init__(
        self,
        id_to_token: Mapping[int, str],
        vocab_size: int,
        tier2_extractor: Optional[Callable[[bytes], dict[str, Any]]] = None,
        alpha: float = 2.0,
    ) -> None:
        self.tier1 = Tier1CompilerGuard(id_to_token=id_to_token, vocab_size=vocab_size, alpha=alpha)
        self.tier2_extractor = tier2_extractor
        self.last_context: Optional[dict[str, Any]] = None
        self.tier1_latencies_ms: list[float] = []
        self.tier2_latencies_ms: list[float] = []

    @property
    def trie(self) -> SymbolTrie:
        return self.tier1.trie

    def apply_tier1_mask(self, logits: torch.Tensor) -> torch.Tensor:
        t0 = time.perf_counter()
        guarded = self.tier1.apply_logit_guard(logits)
        self.tier1_latencies_ms.append((time.perf_counter() - t0) * 1000.0)
        return guarded

    def step_and_maybe_refresh(self, token_text: str, code_prefix_bytes: bytes) -> bool:
        """Advance Tier-1 state and run Tier-2 Clang refresh when a checkpoint is hit."""
        hit_ckpt = self.tier1.step_token_text(token_text)
        if hit_ckpt and self.tier2_extractor is not None and code_prefix_bytes:
            self.refresh_tier2(code_prefix_bytes)
            return True
        return False

    def refresh_tier2(self, code_prefix_bytes: bytes) -> dict[str, Any]:
        if self.tier2_extractor is None:
            raise RuntimeError("No tier2_extractor configured")
        t0 = time.perf_counter()
        env = self.tier2_extractor(code_prefix_bytes)
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        self.tier2_latencies_ms.append(elapsed_ms)
        self.last_context = env

        decls = env.get("context", {}).get("declarations", [])
        syms = [d.get("name", "") for d in decls if d.get("resolution_status") == "resolved"]
        self.tier1.sync_symbols(syms)
        return env
