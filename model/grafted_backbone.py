"""Isolated Grafted-Backbone Architecture (Qwen3.5-2B-Base / Qwen3.5-0.8B-Base / Gemma 4 E2B).

Imports ProgramContextEncoder, SymbolicReasoningCore, GatedCrossAttention, and
TwoTierCompilerGuard read-only without modifying model/architecture.py.
"""

from __future__ import annotations

from dataclasses import dataclass
import sys
from pathlib import Path
from typing import Any, Optional

import torch
import torch.nn as nn
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "model"))

from architecture import (  # noqa: E402
    GatedCrossAttention,
    ModelConfig,
    ProgramContextEncoder,
    SymbolicReasoningCore,
)
from compiler_guard import TwoTierCompilerGuard  # noqa: E402
from graph_adapter import context_json_to_tensors  # noqa: E402

GRAFTED_CONTROL_TOKENS: tuple[str, ...] = (
    "<|domain_model|>",
    "<|UNKNOWN|>",
    "<|gather|>",
    "<|retrieve|>",
    "<|clarify|>",
    "<|oop_arch|>",
    "<|deps_build|>",
    "<|headers|>",
    "<|impl|>",
    "<|tests_verify|>",
    "<|file_start|>",
    "<|file_path|>",
    "<|file_end|>",
    "<|code|>",
    "<|code_end|>",
    "<|compiler_ckpt|>",
    "<|repair_route|>",
    "<|RESOLVED|>",
    "<|UNRESOLVED|>",
    "<|STALE|>",
)

SUPPORTED_BACKBONES = (
    "Qwen/Qwen3.5-2B-Base",
    "Qwen/Qwen3.5-0.8B-Base",
    "google/gemma-4-E2B",
)


@dataclass
class GraftedBackboneConfig:
    backbone_id: str = "Qwen/Qwen3.5-2B-Base"
    d_ctx: int = 512
    d_sym: int = 512
    n_sym_slots: int = 64
    n_sym_iters: int = 4
    cross_attn_stride: int = 4
    cross_attn_heads: int = 8
    freeze_base: bool = True
    unfreeze_top_k: int = 0
    n_node_kinds: int = 64
    n_status_kinds: int = 6
    n_edge_kinds: int = 12
    n_type_cats: int = 128
    n_ast_roles: int = 96
    n_diag_cats: int = 16
    n_failure_routes: int = 4


class _CrossAttnLayerWrapper(nn.Module):
    """Wraps a frozen HF decoder layer and applies zero-init GatedCrossAttention after it."""

    def __init__(self, base_layer: nn.Module, cross_attn: GatedCrossAttention) -> None:
        super().__init__()
        self.base_layer = base_layer
        self.cross_attn = cross_attn
        self._active_h_mem: Optional[torch.Tensor] = None

    def forward(self, *args: Any, **kwargs: Any) -> Any:
        out = self.base_layer(*args, **kwargs)
        h_mem = self._active_h_mem
        if h_mem is None:
            return out
        if isinstance(out, tuple):
            h_code = out[0]
            h_new = self.cross_attn(h_code, h_mem)
            return (h_new,) + out[1:]
        return self.cross_attn(out, h_mem)


def _locate_decoder_layers(base_model: nn.Module) -> nn.ModuleList:
    # Handle Qwen/Llama/Gemma (`model.layers` or `model.language_model.layers`) and GPT2 (`transformer.h`)
    for path in (
        ("model", "layers"),
        ("language_model", "model", "layers"),
        ("model", "language_model", "layers"),
        ("transformer", "h"),
    ):
        cur: Any = base_model
        ok = True
        for attr in path:
            if hasattr(cur, attr):
                cur = getattr(cur, attr)
            else:
                ok = False
                break
        if ok and isinstance(cur, nn.ModuleList):
            return cur
    raise ValueError("Could not locate decoder ModuleList on base_model")


def _infer_hidden_size(base_model: nn.Module) -> int:
    cfg = base_model.config
    if hasattr(cfg, "text_config") and hasattr(cfg.text_config, "hidden_size"):
        return int(cfg.text_config.hidden_size)
    return int(cfg.hidden_size)


class GraftedCompilerModel(nn.Module):
    """Grafts ProgramContextEncoder, SymbolicReasoningCore, and GatedCrossAttention onto an HF backbone."""

    def __init__(
        self,
        base_model: nn.Module,
        tokenizer: Any,
        cfg: GraftedBackboneConfig,
        orig_vocab_size: Optional[int] = None,
    ) -> None:
        super().__init__()
        self.cfg = cfg
        self.tokenizer = tokenizer
        self.base_model = base_model
        self.orig_vocab_size = orig_vocab_size if orig_vocab_size is not None else len(tokenizer)

        # Register 20 OOP/Agentic control tokens if not already present
        missing = [t for t in GRAFTED_CONTROL_TOKENS if t not in tokenizer.get_vocab()]
        if missing:
            tokenizer.add_special_tokens({"additional_special_tokens": missing})
            self.base_model.resize_token_embeddings(len(tokenizer))

        self.hidden_size = _infer_hidden_size(self.base_model)
        self.vocab_size = len(tokenizer)

        # Compatibility shim so graph_adapter.context_json_to_tensors works seamlessly
        self.adapter_cfg = ModelConfig(
            vocab_size=self.vocab_size,
            d_model=self.hidden_size,
            d_ctx=cfg.d_ctx,
            d_sym=cfg.d_sym,
            n_sym_slots=cfg.n_sym_slots,
            n_sym_iters=cfg.n_sym_iters,
            n_node_kinds=cfg.n_node_kinds,
            n_status_kinds=cfg.n_status_kinds,
            n_edge_kinds=cfg.n_edge_kinds,
            n_type_cats=cfg.n_type_cats,
            n_ast_roles=cfg.n_ast_roles,
            n_diag_cats=cfg.n_diag_cats,
            n_failure_routes=cfg.n_failure_routes,
        )

        self.intent_proj = nn.Linear(self.hidden_size, cfg.d_sym, bias=False)
        self.ctx_encoder = ProgramContextEncoder(self.adapter_cfg)
        self.sym_core = SymbolicReasoningCore(self.adapter_cfg)
        self.sym_to_mem = (
            nn.Linear(cfg.d_sym, cfg.d_ctx, bias=False) if cfg.d_sym != cfg.d_ctx else nn.Identity()
        )

        # Auxiliary training heads
        self.type_head = nn.Linear(self.hidden_size, cfg.n_type_cats)
        self.ast_role_head = nn.Linear(self.hidden_size, cfg.n_ast_roles)
        self.sym_ptr_q = nn.Linear(self.hidden_size, cfg.d_ctx, bias=False)
        self.diag_risk_head = nn.Linear(self.hidden_size, cfg.n_diag_cats)
        self.failure_router = nn.Linear(self.hidden_size, cfg.n_failure_routes)

        # Wrap every Nth decoder layer with zero-initialized GatedCrossAttention
        layers = _locate_decoder_layers(self.base_model)
        self.wrapped_indices: list[int] = []
        self.cross_attn_wrappers = nn.ModuleList()
        n_heads = cfg.cross_attn_heads
        while self.hidden_size % n_heads != 0 and n_heads > 1:
            n_heads //= 2
        for idx in range(len(layers)):
            if (idx + 1) % cfg.cross_attn_stride == 0 or (len(layers) < cfg.cross_attn_stride and idx == len(layers) - 1):
                ca = GatedCrossAttention(self.hidden_size, cfg.d_ctx, n_heads=n_heads)
                wrapper = _CrossAttnLayerWrapper(layers[idx], ca)
                layers[idx] = wrapper
                self.wrapped_indices.append(idx)
                self.cross_attn_wrappers.append(wrapper)

        self._emb_hook_handle: Any = None
        self.apply_freeze_policy(freeze_base=cfg.freeze_base, unfreeze_top_k=cfg.unfreeze_top_k)

    @classmethod
    def from_pretrained(
        cls,
        cfg: GraftedBackboneConfig,
        torch_dtype: torch.dtype = torch.float16,
        device_map: Optional[str] = None,
    ) -> "GraftedCompilerModel":
        from transformers import AutoModelForCausalLM, AutoTokenizer  # type: ignore

        tokenizer = AutoTokenizer.from_pretrained(cfg.backbone_id, trust_remote_code=True)
        orig_len = len(tokenizer)
        base_model = AutoModelForCausalLM.from_pretrained(
            cfg.backbone_id,
            torch_dtype=torch_dtype,
            device_map=device_map,
            trust_remote_code=True,
        )
        return cls(base_model=base_model, tokenizer=tokenizer, cfg=cfg, orig_vocab_size=orig_len)

    def apply_freeze_policy(self, freeze_base: bool = True, unfreeze_top_k: int = 0) -> None:
        if self._emb_hook_handle is not None:
            self._emb_hook_handle.remove()
            self._emb_hook_handle = None

        for p in self.base_model.parameters():
            p.requires_grad_(not freeze_base)

        # Always keep grafted modules trainable
        for mod in (
            self.intent_proj,
            self.ctx_encoder,
            self.sym_core,
            self.sym_to_mem,
            self.type_head,
            self.ast_role_head,
            self.sym_ptr_q,
            self.diag_risk_head,
            self.failure_router,
        ):
            for p in mod.parameters():
                p.requires_grad_(True)
        for wrapper in self.cross_attn_wrappers:
            for p in wrapper.cross_attn.parameters():
                p.requires_grad_(True)

        if freeze_base and unfreeze_top_k > 0:
            layers = _locate_decoder_layers(self.base_model)
            for layer in layers[-unfreeze_top_k:]:
                for p in layer.parameters():
                    p.requires_grad_(True)

        # Allow newly added control-token rows in input embedding to train cleanly
        emb = self.base_model.get_input_embeddings()
        if freeze_base and emb is not None and self.vocab_size > self.orig_vocab_size:
            emb.weight.requires_grad_(True)
            cutoff = self.orig_vocab_size

            def _mask_old_rows(grad: torch.Tensor) -> torch.Tensor:
                g = grad.clone()
                g[:cutoff].zero_()
                return g

            self._emb_hook_handle = emb.weight.register_hook(_mask_old_rows)

    def forward(
        self,
        input_ids: torch.Tensor,
        attention_mask: Optional[torch.Tensor] = None,
        node_kinds: Optional[torch.Tensor] = None,
        node_status: Optional[torch.Tensor] = None,
        node_name_emb: Optional[torch.Tensor] = None,
        lang_ext_feats: Optional[torch.Tensor] = None,
        edge_types: Optional[torch.Tensor] = None,
        node_pad_mask: Optional[torch.Tensor] = None,
        past_key_values: Any = None,
        use_cache: bool = False,
        return_aux: bool = False,
    ) -> dict[str, Any]:
        emb_layer = self.base_model.get_input_embeddings()
        h_tok = emb_layer(input_ids)
        h_intent = self.intent_proj(h_tok.to(self.intent_proj.weight.dtype))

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

        for wrapper in self.cross_attn_wrappers:
            wrapper._active_h_mem = h_mem.to(h_tok.dtype)
        try:
            base_out = self.base_model(
                input_ids=input_ids,
                attention_mask=attention_mask,
                past_key_values=past_key_values,
                use_cache=use_cache,
                output_hidden_states=return_aux,
            )
        finally:
            for wrapper in self.cross_attn_wrappers:
                wrapper._active_h_mem = None

        out: dict[str, Any] = {
            "logits": base_out.logits,
            "epistemic_logits": epistemic_logits,
        }
        if use_cache and hasattr(base_out, "past_key_values"):
            out["past_key_values"] = base_out.past_key_values

        if return_aux:
            h_final = base_out.hidden_states[-1].to(self.type_head.weight.dtype)
            out["type_logits"] = self.type_head(h_final)
            out["ast_role_logits"] = self.ast_role_head(h_final)
            out["diag_risk_logits"] = self.diag_risk_head(h_final)
            out["failure_route_logits"] = self.failure_router(h_final[:, -1, :])
            if h_compiler is not None:
                out["symbol_pointer_logits"] = torch.matmul(
                    self.sym_ptr_q(h_final), h_compiler.transpose(-2, -1)
                )
        return out

    @torch.no_grad()
    def generate_with_compiler(
        self,
        prompt_ids: torch.Tensor,
        guard: TwoTierCompilerGuard,
        max_new_tokens: int = 32,
        temperature: float = 0.0,
    ) -> tuple[torch.Tensor, dict[str, Any]]:
        self.eval()
        ids = prompt_ids.clone()
        code_buf: list[str] = []
        id_to_tok = guard.tier1.id_to_token

        for tid in ids[0].tolist():
            txt = id_to_tok.get(tid, "")
            guard.tier1.step_token_text(txt)
            if guard.tier1.in_code_phase and txt not in GRAFTED_CONTROL_TOKENS:
                code_buf.append(txt)

        cached_ctx: dict[str, torch.Tensor] = {}
        if guard.tier2_extractor is not None and code_buf:
            env = guard.refresh_tier2("".join(code_buf).encode("utf-8"))
            cached_ctx, _ = context_json_to_tensors(env, self.adapter_cfg, device=ids.device)

        kvs = None
        cur_in = ids
        for _ in range(max_new_tokens):
            out = self.forward(
                input_ids=cur_in,
                past_key_values=kvs,
                use_cache=True,
                **(cached_ctx if kvs is None else {}),
            )
            kvs = out.get("past_key_values")
            guarded = guard.apply_tier1_mask(out["logits"][0, -1, :])
            if temperature <= 0.0:
                nxt_id = int(torch.argmax(guarded).item())
            else:
                probs = F.softmax(guarded / temperature, dim=-1)
                nxt_id = int(torch.multinomial(probs, num_samples=1).item())

            nxt_t = torch.tensor([[nxt_id]], dtype=ids.dtype, device=ids.device)
            ids = torch.cat([ids, nxt_t], dim=1)
            cur_in = nxt_t

            txt = id_to_tok.get(nxt_id, "")
            if guard.tier1.in_code_phase and txt not in GRAFTED_CONTROL_TOKENS:
                code_buf.append(txt)
            if guard.step_and_maybe_refresh(txt, "".join(code_buf).encode("utf-8")):
                if guard.last_context is not None:
                    cached_ctx, _ = context_json_to_tensors(guard.last_context, self.adapter_cfg, device=ids.device)

        return ids, {
            "generated_tokens": ids.size(1) - prompt_ids.size(1),
            "tier2_refreshes": len(guard.tier2_latencies_ms),
            "synced_symbols": sorted(guard.trie.symbols),
        }

    def save_grafted_checkpoint(self, path: Path, extra_meta: Optional[dict[str, Any]] = None) -> Path:
        """Save ONLY compact grafted modules + added control-token embedding rows."""
        path.parent.mkdir(parents=True, exist_ok=True)
        emb = self.base_model.get_input_embeddings()
        added_emb = emb.weight[self.orig_vocab_size :].detach().cpu() if emb is not None else None
        payload = {
            "cfg": self.cfg,
            "orig_vocab_size": self.orig_vocab_size,
            "wrapped_indices": self.wrapped_indices,
            "intent_proj": self.intent_proj.state_dict(),
            "ctx_encoder": self.ctx_encoder.state_dict(),
            "sym_core": self.sym_core.state_dict(),
            "sym_to_mem": self.sym_to_mem.state_dict(),
            "type_head": self.type_head.state_dict(),
            "ast_role_head": self.ast_role_head.state_dict(),
            "sym_ptr_q": self.sym_ptr_q.state_dict(),
            "diag_risk_head": self.diag_risk_head.state_dict(),
            "failure_router": self.failure_router.state_dict(),
            "cross_attns": [w.cross_attn.state_dict() for w in self.cross_attn_wrappers],
            "added_token_embeddings": added_emb,
            "meta": extra_meta or {},
        }
        torch.save(payload, path)
        return path

    def load_grafted_checkpoint(self, path: Path, map_location: str = "cpu") -> dict[str, Any]:
        payload = torch.load(path, map_location=map_location, weights_only=False)
        self.intent_proj.load_state_dict(payload["intent_proj"])
        self.ctx_encoder.load_state_dict(payload["ctx_encoder"])
        self.sym_core.load_state_dict(payload["sym_core"])
        self.sym_to_mem.load_state_dict(payload["sym_to_mem"])
        self.type_head.load_state_dict(payload["type_head"])
        self.ast_role_head.load_state_dict(payload["ast_role_head"])
        self.sym_ptr_q.load_state_dict(payload["sym_ptr_q"])
        self.diag_risk_head.load_state_dict(payload["diag_risk_head"])
        self.failure_router.load_state_dict(payload["failure_router"])
        for w, sd in zip(self.cross_attn_wrappers, payload["cross_attns"]):
            w.cross_attn.load_state_dict(sd)
        added_emb = payload.get("added_token_embeddings")
        emb = self.base_model.get_input_embeddings()
        if added_emb is not None and emb is not None and added_emb.size(0) == (self.vocab_size - self.orig_vocab_size):
            with torch.no_grad():
                emb.weight[self.orig_vocab_size :].copy_(added_emb.to(emb.weight.device, dtype=emb.weight.dtype))
        return payload.get("meta", {})
