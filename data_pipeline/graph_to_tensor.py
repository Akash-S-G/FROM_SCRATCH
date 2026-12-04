"""Two-Scope Tensor Collator converting Project OOP Graph + Local TU JSON into Module 4 tensors.

Layout of N_MAX_NODES = 256:
  - Slots [0..127]   : Project OOP Graph (interfaces, classes, overrides, ownership, CMake targets)
  - Slots [128..255] : Local Translation-Unit prefix AST / symbols / diagnostics
"""

from __future__ import annotations

import hashlib
from typing import Any, Optional

import torch

PROJECT_OOP_SLOTS = 128
LOCAL_TU_SLOTS = 128
N_MAX_NODES = PROJECT_OOP_SLOTS + LOCAL_TU_SLOTS
LANG_EXT_DIM = 32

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
    "PureVirtualInterface": 15,
    "FieldDecl": 16,
    "EnumDecl": 17,
    "CMakeTarget": 18,
}

OOP_EDGE_TO_ID = {
    "none": 0,
    "inherits": 1,
    "implements": 2,
    "overrides": 3,
    "virtual_pure": 4,
    "member_field": 5,
    "ownership_wrapper": 6,
    "include_dep": 7,
    "links_target": 8,
    "decl_use": 9,
    "diag_span": 10,
}


def _name_embedding(name: str, d_model: int) -> torch.Tensor:
    digest = hashlib.sha256(name.encode("utf-8")).digest()
    gen = torch.Generator().manual_seed(int.from_bytes(digest[:8], "little"))
    return torch.randn(d_model, generator=gen) * 0.02


def encode_context_to_padded_tensors(
    envelope: dict[str, Any],
    d_model: int = 1024,
    n_max: int = N_MAX_NODES,
    n_node_kinds: int = 64,
    project_oop_graph: Optional[dict[str, Any]] = None,
) -> dict[str, torch.Tensor]:
    """Encode Project OOP Graph (slots 0..127) + Local TU JSON (slots 128..255)."""
    node_kinds = torch.zeros(n_max, dtype=torch.long)
    node_status = torch.zeros(n_max, dtype=torch.long)
    node_name_emb = torch.zeros((n_max, d_model), dtype=torch.float32)
    lang_ext_feats = torch.zeros((n_max, LANG_EXT_DIM), dtype=torch.float32)
    edge_types = torch.zeros((n_max, n_max), dtype=torch.long)
    node_mask = torch.ones(n_max, dtype=torch.bool)

    proj_cap = min(PROJECT_OOP_SLOTS, n_max)
    local_start = proj_cap
    local_cap = max(0, n_max - local_start)

    # 1. Encode Project OOP Graph into slots [0..proj_cap-1]
    if project_oop_graph is not None:
        proj_id_to_slot: dict[str, int] = {}
        for idx, pnode in enumerate(project_oop_graph.get("nodes", [])[:proj_cap]):
            proj_id_to_slot[pnode.get("node_id", f"p-{idx}")] = idx
            node_kinds[idx] = KIND_TO_ID.get(pnode.get("kind", ""), 0) % n_node_kinds
            node_status[idx] = STATUS_TO_ID.get(pnode.get("resolution_status", "resolved"), 0)
            node_name_emb[idx] = _name_embedding(pnode.get("name", ""), d_model)
            feats = [0.0] * LANG_EXT_DIM
            feats[0] = 1.0 if pnode.get("is_template") else 0.0
            feats[6] = 1.0 if pnode.get("is_virtual") else 0.0
            feats[7] = 1.0 if pnode.get("is_pure_virtual") else 0.0
            feats[8] = 1.0 if pnode.get("is_const_method") else 0.0
            feats[9] = 1.0 if pnode.get("is_override") else 0.0
            feats[10] = 1.0 if pnode.get("has_ownership_wrapper") else 0.0
            feats[11] = 0.0  # 0.0 = Project OOP Graph scope
            lang_ext_feats[idx] = torch.tensor(feats, dtype=torch.float32)
            node_mask[idx] = False

        for edge in project_oop_graph.get("edges", []):
            s_slot = proj_id_to_slot.get(edge.get("source", ""))
            t_slot = proj_id_to_slot.get(edge.get("target", ""))
            if s_slot is not None and t_slot is not None:
                eid = OOP_EDGE_TO_ID.get(edge.get("edge_type", "none"), 0)
                edge_types[s_slot, t_slot] = eid
                edge_types[t_slot, s_slot] = eid

    # 2. Encode Local Translation-Unit prefix into slots [local_start..n_max-1]
    ctx = envelope.get("context", {})
    oop_rels = ctx.get("oop_relations", [])
    override_sources = {r["source"] for r in oop_rels if r.get("edge_type") == "overrides"}
    ownership_sources = {r["source"] for r in oop_rels if r.get("edge_type") == "ownership_wrapper"}

    local_nodes: list[tuple[int, int, str, list[float], str | None, str | None]] = []
    local_decl_to_slot: dict[str, int] = {}

    for d in ctx.get("declarations", []):
        if len(local_nodes) >= local_cap:
            break
        attrs = d.get("language_specific_attributes", {})
        feats = [0.0] * LANG_EXT_DIM
        feats[0] = 1.0 if attrs.get("is_template") else 0.0
        feats[1] = 1.0 if attrs.get("is_incomplete_at_boundary") else 0.0
        feats[2] = 1.0 if d.get("definition_status") == "definition" else 0.0
        feats[6] = 1.0 if attrs.get("is_virtual") else 0.0
        feats[7] = 1.0 if attrs.get("is_pure_virtual") else 0.0
        feats[8] = 1.0 if attrs.get("is_const_method") else 0.0
        feats[9] = 1.0 if d.get("id") in override_sources else 0.0
        feats[10] = 1.0 if d.get("id") in ownership_sources else 0.0
        feats[11] = 1.0  # 1.0 = Local TU scope
        slot = local_start + len(local_nodes)
        local_decl_to_slot[d["id"]] = slot
        local_nodes.append(
            (
                KIND_TO_ID.get(d.get("kind", ""), 0) % n_node_kinds,
                STATUS_TO_ID.get(d.get("resolution_status", "unresolved"), 2),
                d.get("name", ""),
                feats,
                d.get("id"),
                None,
            )
        )

    for r in ctx.get("references", []):
        if len(local_nodes) >= local_cap:
            break
        feats = [0.0] * LANG_EXT_DIM
        feats[3] = 1.0
        feats[11] = 1.0
        local_nodes.append(
            (
                KIND_TO_ID.get(r.get("reference_kind", ""), 11) % n_node_kinds,
                STATUS_TO_ID.get(r.get("resolution_status", "unresolved"), 2),
                r.get("spelling", ""),
                feats,
                None,
                r.get("resolved_declaration_id"),
            )
        )

    for diag in ctx.get("diagnostics", []):
        if len(local_nodes) >= local_cap:
            break
        feats = [0.0] * LANG_EXT_DIM
        feats[4] = 1.0 if diag.get("is_incomplete_prefix_artifact") else 0.0
        feats[5] = 1.0 if diag.get("severity") in ("error", "fatal") else 0.0
        feats[11] = 1.0
        local_nodes.append(
            (
                KIND_TO_ID["diagnostic"],
                STATUS_TO_ID.get(diag.get("status", "unresolved"), 2),
                diag.get("message", "")[:64],
                feats,
                None,
                None,
            )
        )

    for i, (kind_id, status_id, name, feats, _, ref_tgt) in enumerate(local_nodes):
        slot = local_start + i
        node_kinds[slot] = kind_id
        node_status[slot] = status_id
        node_name_emb[slot] = _name_embedding(name, d_model)
        lang_ext_feats[slot] = torch.tensor(feats, dtype=torch.float32)
        node_mask[slot] = False
        if ref_tgt and ref_tgt in local_decl_to_slot:
            tgt_slot = local_decl_to_slot[ref_tgt]
            edge_types[slot, tgt_slot] = OOP_EDGE_TO_ID["decl_use"]
            edge_types[tgt_slot, slot] = OOP_EDGE_TO_ID["decl_use"]

    return {
        "node_kinds": node_kinds,
        "node_status": node_status,
        "node_name_emb": node_name_emb,
        "lang_ext_feats": lang_ext_feats,
        "edge_types": edge_types,
        "node_mask": node_mask,
    }


def collate_graph_batch(
    envelopes: list[dict[str, Any]],
    d_model: int = 1024,
    n_max: int = N_MAX_NODES,
    project_oop_graphs: Optional[list[Optional[dict[str, Any]]]] = None,
) -> dict[str, torch.Tensor]:
    """Collate a batch of Two-Scope graphs into [B, N_max, ...] tensors."""
    encoded = [
        encode_context_to_padded_tensors(
            env,
            d_model=d_model,
            n_max=n_max,
            project_oop_graph=(project_oop_graphs[i] if project_oop_graphs else None),
        )
        for i, env in enumerate(envelopes)
    ]
    return {k: torch.stack([item[k] for item in encoded], dim=0) for k in encoded[0]}
