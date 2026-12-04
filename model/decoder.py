"""Two-tier compiler-conditioned autoregressive decoder loop for CPU inference."""

from __future__ import annotations

from typing import Callable, Mapping, Optional

import torch
import torch.nn.functional as F

from architecture import CompilerAwareCodeModel
from graph_adapter import context_json_to_tensors
from tier1_guard import Tier1CompilerGuard


class CompilerAwareDecoder:
    """Runs autoregressive generation with Tier-1 per-token guard + Tier-2 Clang checkpoints."""

    def __init__(
        self,
        model: CompilerAwareCodeModel,
        id_to_token: Mapping[int, str],
        tier2_extractor: Optional[Callable[[bytes], dict]] = None,
        alpha: float = 2.0,
    ) -> None:
        self.model = model
        self.id_to_token = dict(id_to_token)
        self.tier2_extractor = tier2_extractor
        self.guard = Tier1CompilerGuard(
            id_to_token=self.id_to_token,
            vocab_size=model.cfg.vocab_size,
            alpha=alpha,
        )

    @torch.no_grad()
    def generate(
        self,
        prompt_ids: torch.Tensor,
        max_new_tokens: int = 32,
        temperature: float = 0.0,
        eos_token_id: Optional[int] = None,
    ) -> tuple[torch.Tensor, dict]:
        """Generate tokens on CPU with Tier-1 masking and Tier-2 compiler refreshes."""
        self.model.eval()
        ids = prompt_ids.clone()
        assert ids.dim() == 2 and ids.size(0) == 1, "Expected batch size 1 for CPU decode loop"

        # Replay prompt tokens through Tier-1 guard to establish phase & delimiter depth
        code_buffer = []
        for tid in ids[0].tolist():
            tok_txt = self.id_to_token.get(tid, "")
            self.guard.step_token_text(tok_txt)
            if self.guard.in_code_phase and tok_txt != "<|code|>":
                code_buffer.append(tok_txt)

        cached_ctx: dict[str, torch.Tensor] = {}
        tier2_refreshes = 0

        if self.tier2_extractor is not None and code_buffer:
            env = self.tier2_extractor("".join(code_buffer).encode("utf-8"))
            cached_ctx, syms = context_json_to_tensors(env, self.model.cfg)
            self.guard.sync_symbols(syms)
            tier2_refreshes += 1

        for _ in range(max_new_tokens):
            out = self.model(input_ids=ids, **cached_ctx)
            next_logits = out["logits"][0, -1, :]
            guarded_logits = self.guard.apply_logit_guard(next_logits)

            if temperature <= 0.0:
                next_id = int(torch.argmax(guarded_logits).item())
            else:
                probs = F.softmax(guarded_logits / temperature, dim=-1)
                next_id = int(torch.multinomial(probs, num_samples=1).item())

            next_tensor = torch.tensor([[next_id]], dtype=ids.dtype, device=ids.device)
            ids = torch.cat([ids, next_tensor], dim=1)

            tok_txt = self.id_to_token.get(next_id, "")
            hit_ckpt = self.guard.step_token_text(tok_txt)
            if self.guard.in_code_phase and tok_txt != "<|code|>":
                code_buffer.append(tok_txt)

            if hit_ckpt and self.tier2_extractor is not None and code_buffer:
                env = self.tier2_extractor("".join(code_buffer).encode("utf-8"))
                cached_ctx, syms = context_json_to_tensors(env, self.model.cfg)
                self.guard.sync_symbols(syms)
                tier2_refreshes += 1

            if eos_token_id is not None and next_id == eos_token_id:
                break

        stats = {
            "generated_tokens": ids.size(1) - prompt_ids.size(1),
            "tier2_refreshes": tier2_refreshes,
            "final_in_code_phase": self.guard.in_code_phase,
            "synced_symbols": sorted(self.guard.trie.symbols),
        }
        return ids, stats
