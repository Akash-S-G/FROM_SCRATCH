"""Compact uint16 + zstd shard serialization and deserialization."""

from __future__ import annotations

import io
import subprocess
import sys
from pathlib import Path
from typing import Any

import torch

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "data_pipeline"))

from graph_to_tensor import N_MAX_NODES, encode_context_to_padded_tensors  # noqa: E402


def compact_trace_record(shard: dict[str, Any], d_model: int = 64) -> dict[str, Any]:
    """Convert a full trace shard into compact uint16/uint8/float16 representation (no trace_text)."""
    ckpt = shard["checkpoints"][0] if shard.get("checkpoints") else {"local_tu_graph_t": {}, "aux_labels_t": {}}
    encoded = encode_context_to_padded_tensors(
        ckpt.get("local_tu_graph_t", {}),
        d_model=d_model,
        n_max=N_MAX_NODES,
        project_oop_graph=shard.get("project_oop_graph"),
    )
    edge_mat = encoded["edge_types"]
    nz = torch.nonzero(edge_mat, as_tuple=False)
    if nz.numel() > 0:
        vals = edge_mat[nz[:, 0], nz[:, 1]].unsqueeze(1)
        edges_coo = torch.cat([nz, vals], dim=1).to(torch.uint16)
    else:
        edges_coo = torch.zeros((0, 3), dtype=torch.uint16)

    aux = ckpt.get("aux_labels_t", {})
    aux_vec = torch.tensor(
        [
            aux.get("type_category_id", 0),
            aux.get("ast_role_id", 0),
            aux.get("diag_risk_id", 0),
            min(aux.get("resolved_decl_count", 0), 65535),
            min(aux.get("target_decl_idx", 0), 65535),
        ],
        dtype=torch.uint16,
    )

    return {
        "project_id": shard["project_id"],
        "token_ids": torch.tensor(shard["token_ids"], dtype=torch.uint16),
        "node_kinds": encoded["node_kinds"].to(torch.uint8),
        "node_status": encoded["node_status"].to(torch.uint8),
        "lang_ext_feats": encoded["lang_ext_feats"].to(torch.float16),
        "node_mask": encoded["node_mask"],
        "edges_coo": edges_coo,
        "aux_labels": aux_vec,
    }


def save_zst_pt(records: list[dict[str, Any]], out_path: Path) -> int:
    """Serialize records with torch.save and compress via zstd into *.pt.zst."""
    out_path.parent.mkdir(parents=True, exist_ok=True)
    buf = io.BytesIO()
    torch.save(records, buf)
    raw = buf.getvalue()

    if out_path.suffix == ".zst":
        proc = subprocess.run(
            ["zstd", "-q", "-3", "-c"],
            input=raw,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            check=True,
        )
        out_path.write_bytes(proc.stdout)
        return len(proc.stdout)
    out_path.write_bytes(raw)
    return len(raw)


def load_zst_pt(path: Path) -> list[dict[str, Any]]:
    """Load either *.pt.zst or uncompressed *.pt shard."""
    if path.suffix == ".zst":
        proc = subprocess.run(
            ["zstd", "-d", "-q", "-c", str(path)],
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            check=True,
        )
        return torch.load(io.BytesIO(proc.stdout), map_location="cpu", weights_only=False)
    return torch.load(path, map_location="cpu", weights_only=False)
