"""From-scratch CPU-friendly neural-symbolic compiler-aware C++20 model (v1).

Implements:
- Module 4: Prefix-Causal Program-Context Graph Encoder (edge-biased Graph Transformer)
- Module 3: Learned Symbolic Reasoning Core (weight-tied iterative slot refinement)
- Module 5: Compiler-Conditioned GQA Decoder (RoPE, SwiGLU, zero-init GatedCrossAttention,
            sparse structural attention bias, weight-tied embeddings, and auxiliary heads)
"""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Optional

import torch
import torch.nn as nn
import torch.nn.functional as F

CONTROL_TOKENS: tuple[str, ...] = (
    "<|task|>",
    "<|constraints|>",
    "<|unknowns|>",
    "<|domain_model|>",
    "<|oop_arch|>",
    "<|deps_build|>",
    "<|design|>",
    "<|deps|>",
    "<|interfaces|>",
    "<|plan|>",
    "<|headers|>",
    "<|impl|>",
    "<|tests_verify|>",
    "<|file_start|>",
    "<|file_end|>",
    "<|code|>",
    "<|compiler_ckpt|>",
    "<|verify|>",
    "<|gather|>",
    "<|retrieve|>",
    "<|repair_route|>",
    "<|clarify|>",
    "<|RESOLVED|>",
    "<|UNRESOLVED|>",
    "<|STALE|>",
    "<|UNKNOWN|>",
)


@dataclass
class ModelConfig:
    vocab_size: int = 49152
    max_seq_len: int = 8192
    rope_theta: float = 500000.0
    d_model: int = 1024
    n_layers: int = 24
    n_heads: int = 16
    n_kv_heads: int = 4
    d_ff: int = 2816
    d_ctx: int = 512
    d_sym: int = 512
    n_sym_slots: int = 64
    n_sym_iters: int = 4
    cross_attn_layers: tuple[int, ...] = (4, 8, 12, 16, 20, 23)
    n_node_kinds: int = 64
    n_status_kinds: int = 6
    n_edge_kinds: int = 12
    n_lang_ext_feats: int = 32
    n_type_cats: int = 128
    n_ast_roles: int = 96
    n_diag_cats: int = 16
    n_failure_routes: int = 4

    @classmethod
    def v1_small(cls) -> "ModelConfig":
        return cls()

    @classmethod
    def v1_base(cls) -> "ModelConfig":
        return cls(
            max_seq_len=16384,
            d_model=1536,
            n_layers=28,
            n_heads=24,
            n_kv_heads=4,
            d_ff=4096,
            d_ctx=768,
            d_sym=768,
            cross_attn_layers=(4, 8, 12, 16, 20, 24, 27),
        )


def _apply_rope(x: torch.Tensor, theta: float = 500000.0, offset: int = 0) -> torch.Tensor:
    """Apply Rotary Position Embeddings to [B, n_heads, T, d_head] starting at position offset."""
    _, _, T, D = x.shape
    half = D // 2
    freqs = 1.0 / (theta ** (torch.arange(0, half, device=x.device, dtype=torch.float32) * 2.0 / D))
    pos = torch.arange(offset, offset + T, device=x.device, dtype=torch.float32)
    angles = torch.outer(pos, freqs)  # [T, half]
    cos = angles.cos().to(x.dtype)[None, None, :, :]
    sin = angles.sin().to(x.dtype)[None, None, :, :]
    x1, x2 = x[..., :half], x[..., half:]
    return torch.cat([x1 * cos - x2 * sin, x1 * sin + x2 * cos], dim=-1)


class SwiGLU(nn.Module):
    def __init__(self, d_model: int, d_ff: int) -> None:
        super().__init__()
        self.w_gate = nn.Linear(d_model, d_ff, bias=False)
        self.w_up = nn.Linear(d_model, d_ff, bias=False)
        self.w_down = nn.Linear(d_ff, d_model, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.w_down(F.silu(self.w_gate(x)) * self.w_up(x))


class EdgeBiasedGraphLayer(nn.Module):
    """Single Graph Transformer layer with learned edge-type attention bias."""

    def __init__(self, d_ctx: int, n_heads: int = 8, n_edge_kinds: int = 12) -> None:
        super().__init__()
        self.n_heads = n_heads
        self.d_head = d_ctx // n_heads
        self.norm1 = nn.RMSNorm(d_ctx)
        self.norm2 = nn.RMSNorm(d_ctx)
        self.qkv = nn.Linear(d_ctx, d_ctx * 3, bias=False)
        self.o_proj = nn.Linear(d_ctx, d_ctx, bias=False)
        self.edge_bias = nn.Embedding(n_edge_kinds, n_heads)
        self.ffn = SwiGLU(d_ctx, d_ctx * 3)

    def forward(
        self,
        h: torch.Tensor,
        edge_types: Optional[torch.Tensor] = None,
        node_pad_mask: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        B, N, D = h.shape
        x = self.norm1(h)
        q, k, v = self.qkv(x).chunk(3, dim=-1)
        q = q.view(B, N, self.n_heads, self.d_head).transpose(1, 2)
        k = k.view(B, N, self.n_heads, self.d_head).transpose(1, 2)
        v = v.view(B, N, self.n_heads, self.d_head).transpose(1, 2)

        scores = torch.matmul(q, k.transpose(-2, -1)) / math.sqrt(self.d_head)
        if edge_types is not None:
            # edge_types: [B, N, N] -> bias [B, n_heads, N, N]
            bias = self.edge_bias(edge_types).permute(0, 3, 1, 2)
            scores = scores + bias
        if node_pad_mask is not None:
            # node_pad_mask: [B, N] bool where True means pad/masked
            scores = scores.masked_fill(node_pad_mask[:, None, None, :], float("-inf"))

        attn = F.softmax(scores, dim=-1)
        out = torch.matmul(attn, v).transpose(1, 2).contiguous().view(B, N, D)
        h = h + self.o_proj(out)
        h = h + self.ffn(self.norm2(h))
        return h


class ProgramContextEncoder(nn.Module):
    """Module 4: 4-layer edge-biased Graph Transformer over prefix-causal Clang state."""

    def __init__(self, cfg: ModelConfig) -> None:
        super().__init__()
        self.kind_emb = nn.Embedding(cfg.n_node_kinds, cfg.d_ctx)
        self.status_emb = nn.Embedding(cfg.n_status_kinds, cfg.d_ctx)
        self.name_proj = nn.Linear(cfg.d_model, cfg.d_ctx, bias=False)
        self.lang_ext_proj = nn.Linear(cfg.n_lang_ext_feats, cfg.d_ctx, bias=False)
        self.layers = nn.ModuleList(
            [EdgeBiasedGraphLayer(cfg.d_ctx, n_heads=8, n_edge_kinds=cfg.n_edge_kinds) for _ in range(4)]
        )

    def forward(
        self,
        node_kinds: torch.Tensor,
        node_status: torch.Tensor,
        node_name_emb: torch.Tensor,
        lang_ext_feats: torch.Tensor,
        edge_types: Optional[torch.Tensor] = None,
        node_pad_mask: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        h = (
            self.kind_emb(node_kinds)
            + self.status_emb(node_status)
            + self.name_proj(node_name_emb)
            + self.lang_ext_proj(lang_ext_feats)
        )
        for layer in self.layers:
            h = layer(h, edge_types=edge_types, node_pad_mask=node_pad_mask)
        return h  # [B, N_nodes, d_ctx]


class SymbolicReasoningCore(nn.Module):
    """Module 3: Weight-tied iterative slot-relation network."""

    def __init__(self, cfg: ModelConfig) -> None:
        super().__init__()
        self.slots = nn.Parameter(torch.randn(1, cfg.n_sym_slots, cfg.d_sym) * 0.02)
        self.n_iters = cfg.n_sym_iters
        self.cross_attn = nn.MultiheadAttention(cfg.d_sym, num_heads=8, batch_first=True)
        self.self_attn = nn.MultiheadAttention(cfg.d_sym, num_heads=8, batch_first=True)
        self.ffn = SwiGLU(cfg.d_sym, cfg.d_sym * 3)
        self.norm1 = nn.RMSNorm(cfg.d_sym)
        self.norm2 = nn.RMSNorm(cfg.d_sym)
        self.norm3 = nn.RMSNorm(cfg.d_sym)
        self.epistemic_head = nn.Linear(cfg.d_sym, 4)  # supported / violated / unresolved / unknown

    def forward(self, h_mem_in: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        s = self.slots.expand(h_mem_in.size(0), -1, -1)
        for _ in range(self.n_iters):
            q1 = self.norm1(s)
            s = s + self.cross_attn(q1, h_mem_in, h_mem_in, need_weights=False)[0]
            q2 = self.norm2(s)
            s = s + self.self_attn(q2, q2, q2, need_weights=False)[0]
            s = s + self.ffn(self.norm3(s))
        return s, self.epistemic_head(s)


class GQAAttention(nn.Module):
    """Causal Grouped-Query Attention with RoPE, KV cache, and optional sparse structural bias."""

    def __init__(self, cfg: ModelConfig) -> None:
        super().__init__()
        self.n_heads = cfg.n_heads
        self.n_kv_heads = cfg.n_kv_heads
        self.n_rep = cfg.n_heads // cfg.n_kv_heads
        self.d_head = cfg.d_model // cfg.n_heads
        self.rope_theta = cfg.rope_theta

        self.q_proj = nn.Linear(cfg.d_model, cfg.n_heads * self.d_head, bias=False)
        self.k_proj = nn.Linear(cfg.d_model, cfg.n_kv_heads * self.d_head, bias=False)
        self.v_proj = nn.Linear(cfg.d_model, cfg.n_kv_heads * self.d_head, bias=False)
        self.o_proj = nn.Linear(cfg.n_heads * self.d_head, cfg.d_model, bias=False)

    def forward(
        self,
        x: torch.Tensor,
        struct_bias: Optional[torch.Tensor] = None,
        past_kv: Optional[tuple[torch.Tensor, torch.Tensor]] = None,
        use_cache: bool = False,
    ) -> torch.Tensor | tuple[torch.Tensor, tuple[torch.Tensor, torch.Tensor]]:
        B, T, D = x.shape
        offset = past_kv[0].size(2) if past_kv is not None else 0
        q = self.q_proj(x).view(B, T, self.n_heads, self.d_head).transpose(1, 2)
        k = self.k_proj(x).view(B, T, self.n_kv_heads, self.d_head).transpose(1, 2)
        v = self.v_proj(x).view(B, T, self.n_kv_heads, self.d_head).transpose(1, 2)

        q = _apply_rope(q, self.rope_theta, offset=offset)
        k = _apply_rope(k, self.rope_theta, offset=offset)

        if past_kv is not None:
            k = torch.cat([past_kv[0], k], dim=2)
            v = torch.cat([past_kv[1], v], dim=2)
        present_kv = (k, v) if use_cache else None

        k_rep = k.repeat_interleave(self.n_rep, dim=1) if self.n_rep > 1 else k
        v_rep = v.repeat_interleave(self.n_rep, dim=1) if self.n_rep > 1 else v

        total_len = k.size(2)
        if T == 1 and past_kv is not None:
            attn_mask = struct_bias
        else:
            causal = torch.triu(
                torch.full((T, total_len), float("-inf"), device=x.device, dtype=x.dtype),
                diagonal=offset + 1,
            )
            attn_mask = causal[None, None, :, :]
            if struct_bias is not None:
                attn_mask = attn_mask + struct_bias

        out = F.scaled_dot_product_attention(q, k_rep, v_rep, attn_mask=attn_mask)
        projected = self.o_proj(out.transpose(1, 2).contiguous().view(B, T, D))
        if use_cache:
            return projected, present_kv  # type: ignore[return-value]
        return projected


GroupedQueryAttention = GQAAttention


class GatedCrossAttention(nn.Module):
    def __init__(self, d_model: int, d_mem: int, n_heads: int = 8) -> None:
        super().__init__()
        self.norm_q = nn.RMSNorm(d_model)
        self.norm_kv = nn.RMSNorm(d_mem)
        self.q_proj = nn.Linear(d_model, d_model, bias=False)
        self.k_proj = nn.Linear(d_mem, d_model, bias=False)
        self.v_proj = nn.Linear(d_mem, d_model, bias=False)
        self.o_proj = nn.Linear(d_model, d_model, bias=False)
        self.gate_proj = nn.Linear(d_model * 2, d_model)
        self.gamma = nn.Parameter(torch.zeros(1))  # zero-init for stable staged training
        self.n_heads = n_heads
        self.d_head = d_model // n_heads

    def forward(
        self,
        h_code: torch.Tensor,
        h_mem: torch.Tensor,
        mem_mask: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        B, T, D = h_code.shape
        M = h_mem.shape[1]
        q = self.q_proj(self.norm_q(h_code)).view(B, T, self.n_heads, self.d_head).transpose(1, 2)
        kv_in = self.norm_kv(h_mem)
        k = self.k_proj(kv_in).view(B, M, self.n_heads, self.d_head).transpose(1, 2)
        v = self.v_proj(kv_in).view(B, M, self.n_heads, self.d_head).transpose(1, 2)

        ctx = F.scaled_dot_product_attention(q, k, v, attn_mask=mem_mask)
        ctx = self.o_proj(ctx.transpose(1, 2).contiguous().view(B, T, D))
        gate = torch.sigmoid(self.gate_proj(torch.cat([h_code, ctx], dim=-1)))
        return h_code + torch.tanh(self.gamma) * (gate * ctx)


class DecoderBlock(nn.Module):
    def __init__(self, cfg: ModelConfig, has_cross_attn: bool) -> None:
        super().__init__()
        self.norm1 = nn.RMSNorm(cfg.d_model)
        self.attn = GQAAttention(cfg)
        self.cross_attn = GatedCrossAttention(cfg.d_model, cfg.d_ctx, n_heads=8) if has_cross_attn else None
        self.norm2 = nn.RMSNorm(cfg.d_model)
        self.ffn = SwiGLU(cfg.d_model, cfg.d_ff)

    def forward(
        self,
        x: torch.Tensor,
        h_mem: Optional[torch.Tensor] = None,
        mem_mask: Optional[torch.Tensor] = None,
        struct_bias: Optional[torch.Tensor] = None,
        past_kv: Optional[tuple[torch.Tensor, torch.Tensor]] = None,
        use_cache: bool = False,
    ) -> torch.Tensor | tuple[torch.Tensor, tuple[torch.Tensor, torch.Tensor]]:
        if use_cache:
            attn_out, present_kv = self.attn(
                self.norm1(x), struct_bias=struct_bias, past_kv=past_kv, use_cache=True
            )
            x = x + attn_out
        else:
            x = x + self.attn(self.norm1(x), struct_bias=struct_bias)
            present_kv = None
        if self.cross_attn is not None and h_mem is not None:
            x = self.cross_attn(x, h_mem, mem_mask=mem_mask)
        x = x + self.ffn(self.norm2(x))
        if use_cache:
            return x, present_kv  # type: ignore[return-value]
        return x


class CompilerAwareCodeModel(nn.Module):
    """Complete v1 neural-symbolic, compiler-conditioned C++20 code generation model."""

    def __init__(self, cfg: ModelConfig) -> None:
        super().__init__()
        self.cfg = cfg
        self.tok_emb = nn.Embedding(cfg.vocab_size, cfg.d_model)
        self.intent_proj = nn.Linear(cfg.d_model, cfg.d_sym, bias=False)
        self.ctx_encoder = ProgramContextEncoder(cfg)
        self.sym_core = SymbolicReasoningCore(cfg)
        self.sym_to_mem = (
            nn.Linear(cfg.d_sym, cfg.d_ctx, bias=False) if cfg.d_sym != cfg.d_ctx else nn.Identity()
        )

        cross_set = set(cfg.cross_attn_layers)
        self.blocks = nn.ModuleList(
            [DecoderBlock(cfg, has_cross_attn=(i in cross_set)) for i in range(cfg.n_layers)]
        )
        self.final_norm = nn.RMSNorm(cfg.d_model)
        self.lm_head = nn.Linear(cfg.d_model, cfg.vocab_size, bias=False)
        self.lm_head.weight = self.tok_emb.weight  # weight-tied embeddings

        # Auxiliary training heads (zero inference cost on CPU)
        self.type_head = nn.Linear(cfg.d_model, cfg.n_type_cats)
        self.ast_role_head = nn.Linear(cfg.d_model, cfg.n_ast_roles)
        self.ptr_proj = nn.Linear(cfg.d_model, cfg.d_ctx, bias=False)
        self.diag_risk_head = nn.Linear(cfg.d_model, cfg.n_diag_cats)
        self.failure_router_head = nn.Linear(cfg.d_model, cfg.n_failure_routes)

        self.apply(self._init_weights)
        resid_std = 0.02 / math.sqrt(2 * cfg.n_layers)
        for name, param in self.named_parameters():
            if name.endswith("o_proj.weight") or name.endswith("w_down.weight"):
                nn.init.normal_(param, mean=0.0, std=resid_std)

    def _init_weights(self, module: nn.Module) -> None:
        if isinstance(module, nn.Linear):
            nn.init.normal_(module.weight, mean=0.0, std=0.02)
            if module.bias is not None:
                nn.init.zeros_(module.bias)
        elif isinstance(module, nn.Embedding):
            nn.init.normal_(module.weight, mean=0.0, std=0.02)

    def count_parameters(self, unique_only: bool = True) -> int:
        if unique_only:
            return sum({id(p): p.numel() for p in self.parameters()}.values())
        return sum(p.numel() for p in self.parameters())

    def forward(
        self,
        input_ids: torch.Tensor,
        node_kinds: Optional[torch.Tensor] = None,
        node_status: Optional[torch.Tensor] = None,
        node_name_emb: Optional[torch.Tensor] = None,
        lang_ext_feats: Optional[torch.Tensor] = None,
        edge_types: Optional[torch.Tensor] = None,
        node_pad_mask: Optional[torch.Tensor] = None,
        struct_bias: Optional[torch.Tensor] = None,
        past_key_values: Optional[list[tuple[torch.Tensor, torch.Tensor]]] = None,
        use_cache: bool = False,
        return_aux: bool = False,
    ) -> dict[str, torch.Tensor | list[tuple[torch.Tensor, torch.Tensor]]]:
        h_code = self.tok_emb(input_ids)
        h_intent = self.intent_proj(h_code)

        if node_kinds is not None:
            h_compiler = self.ctx_encoder(
                node_kinds=node_kinds,
                node_status=node_status,
                node_name_emb=node_name_emb,
                lang_ext_feats=lang_ext_feats,
                edge_types=edge_types,
                node_pad_mask=node_pad_mask,
            )
            sym_in = torch.cat([h_intent, h_compiler], dim=1)
        else:
            h_compiler = None
            sym_in = h_intent

        h_sym, epistemic_logits = self.sym_core(sym_in)
        h_sym_mem = self.sym_to_mem(h_sym)
        h_mem = torch.cat([h_sym_mem, h_compiler], dim=1) if h_compiler is not None else h_sym_mem

        next_kvs: list[tuple[torch.Tensor, torch.Tensor]] = []
        for idx, block in enumerate(self.blocks):
            layer_past = past_key_values[idx] if past_key_values is not None else None
            if use_cache:
                h_code, present_kv = block(
                    h_code,
                    h_mem=h_mem,
                    struct_bias=struct_bias,
                    past_kv=layer_past,
                    use_cache=True,
                )
                next_kvs.append(present_kv)
            else:
                h_code = block(h_code, h_mem=h_mem, struct_bias=struct_bias)

        h_final = self.final_norm(h_code)
        logits = self.lm_head(h_final)

        out: dict[str, torch.Tensor | list[tuple[torch.Tensor, torch.Tensor]]] = {
            "logits": logits,
            "epistemic_logits": epistemic_logits,
        }
        if use_cache:
            out["past_key_values"] = next_kvs
        if return_aux:
            out["type_logits"] = self.type_head(h_final)
            out["ast_role_logits"] = self.ast_role_head(h_final)
            out["diag_risk_logits"] = self.diag_risk_head(h_final)
            out["failure_route_logits"] = self.failure_router_head(h_final[:, -1, :])
            if h_compiler is not None:
                # Bilinear pointer logits [B, T, N_nodes]
                out["symbol_pointer_logits"] = torch.matmul(
                    self.ptr_proj(h_final), h_compiler.transpose(-2, -1)
                )
        return out
