"""Adapter converting docs/08 JSON compiler context into bounded Module 4 tensors."""

from __future__ import annotations

import hashlib
from typing import Any

import torch

from architecture import ModelConfig

STATUS_TO_ID = {
    "resolved": 0,
    "partially_resolved": 1,
    "unresolved": 2,
    "stale": 3,
    "incomplete_prefix_artifact": 4,
    "not_applicable": 5,
}

KIND_TO_ID = {
    "TranslationUnit": 1,
    "FunctionDecl": 2,
    "VarDecl": 3,
    "ParmDecl": 4,
    "StructDecl": 5,
    "ClassDecl": 6,
    "CXXMethod": 7,
    "Namespace": 8,
    "FunctionTemplate": 9,
    "ClassTemplate": 10,
    "DeclRefExpr": 11,
    "CallExpr": 12,
    "TypeRef": 13,
    "diagnostic": 14,
}

EDGE_NONE = 0
EDGE_SCOPE_MEMBER = 1
EDGE_DECL_USE = 2
EDGE_DIAG_SPAN = 3


def _deterministic_name_vec(name: str, d_model: int) -> torch.Tensor:
    """Fast deterministic projection for node identifier strings when no tokenizer pool is passed."""
    digest = hashlib.sha256(name.encode("utf-8")).digest()
    gen = torch.Generator().manual_seed(int.from_bytes(digest[:8], "little"))
    return torch.randn(d_model, generator=gen) * 0.02


def context_json_to_tensors(
    envelope: dict[str, Any],
    cfg: ModelConfig,
    max_nodes: int = 256,
    device: torch.device | str = "cpu",
) -> tuple[dict[str, torch.Tensor], list[str]]:
    """Convert prefix-causal extractor JSON into Module 4 tensors + resolved symbol names."""
    ctx = envelope.get("context", {})
    nodes: list[dict[str, Any]] = []
    resolved_symbols: list[str] = []

    decl_id_to_idx: dict[str, int] = {}

    for d in ctx.get("declarations", []):
        if len(nodes) >= max_nodes:
            break
        idx = len(nodes)
        decl_id_to_idx[d["id"]] = idx
        name = d.get("name", "")
        if d.get("resolution_status") == "resolved" and name:
            resolved_symbols.append(name)
        nodes.append(
            {
                "kind_id": KIND_TO_ID.get(d.get("kind", ""), 0) % cfg.n_node_kinds,
                "status_id": STATUS_TO_ID.get(d.get("resolution_status", "unresolved"), 2),
                "name": name,
                "is_template": 1.0 if d.get("language_specific_attributes", {}).get("is_template") else 0.0,
                "is_incomplete": 1.0
                if d.get("language_specific_attributes", {}).get("is_incomplete_at_boundary")
                else 0.0,
                "ref_target_idx": None,
            }
        )

    for r in ctx.get("references", []):
        if len(nodes) >= max_nodes:
            break
        target_id = r.get("resolved_declaration_id")
        nodes.append(
            {
                "kind_id": KIND_TO_ID.get(r.get("reference_kind", ""), 11) % cfg.n_node_kinds,
                "status_id": STATUS_TO_ID.get(r.get("resolution_status", "unresolved"), 2),
                "name": r.get("spelling", ""),
                "is_template": 0.0,
                "is_incomplete": 0.0,
                "ref_target_idx": decl_id_to_idx.get(target_id) if target_id else None,
            }
        )

    for diag in ctx.get("diagnostics", []):
        if len(nodes) >= max_nodes:
            break
        nodes.append(
            {
                "kind_id": KIND_TO_ID["diagnostic"],
                "status_id": STATUS_TO_ID.get(diag.get("status", "unresolved"), 2),
                "name": diag.get("message", "")[:64],
                "is_template": 0.0,
                "is_incomplete": 1.0 if diag.get("is_incomplete_prefix_artifact") else 0.0,
                "ref_target_idx": None,
            }
        )

    n = max(1, len(nodes))
    node_kinds = torch.zeros((1, n), dtype=torch.long, device=device)
    node_status = torch.zeros((1, n), dtype=torch.long, device=device)
    node_name_emb = torch.zeros((1, n, cfg.d_model), dtype=torch.float32, device=device)
    lang_ext_feats = torch.zeros((1, n, cfg.n_lang_ext_feats), dtype=torch.float32, device=device)
    edge_types = torch.zeros((1, n, n), dtype=torch.long, device=device)
    node_pad_mask = torch.zeros((1, n), dtype=torch.bool, device=device)

    if not nodes:
        node_pad_mask[0, 0] = True
    else:
        for i, node in enumerate(nodes):
            node_kinds[0, i] = node["kind_id"]
            node_status[0, i] = node["status_id"]
            node_name_emb[0, i] = _deterministic_name_vec(node["name"], cfg.d_model)
            lang_ext_feats[0, i, 0] = node["is_template"]
            lang_ext_feats[0, i, 1] = node["is_incomplete"]
            tgt = node["ref_target_idx"]
            if tgt is not None and tgt < n:
                edge_types[0, i, tgt] = EDGE_DECL_USE
                edge_types[0, tgt, i] = EDGE_DECL_USE

    tensors = {
        "node_kinds": node_kinds,
        "node_status": node_status,
        "node_name_emb": node_name_emb,
        "lang_ext_feats": lang_ext_feats,
        "edge_types": edge_types,
        "node_pad_mask": node_pad_mask,
    }
    return tensors, sorted(set(resolved_symbols))
