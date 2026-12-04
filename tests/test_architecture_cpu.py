"""CPU verification suite for v1 architecture, KV cache, gamma=0 equivalence, collator, and 50-line Clang smoke test."""

from __future__ import annotations

import resource
import sys
import time
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "model"))
sys.path.insert(0, str(ROOT / "data_pipeline"))
sys.path.insert(0, str(ROOT / "tools" / "cpp_context_extractor"))

from architecture import CompilerAwareCodeModel, ModelConfig  # noqa: E402
from compiler_guard import TwoTierCompilerGuard  # noqa: E402
from extract_context import PersistentPrefixExtractor, extract_prefix_context, extract_project_oop_graph  # noqa: E402
from graph_to_tensor import KIND_TO_ID, LOCAL_TU_SLOTS, N_MAX_NODES, PROJECT_OOP_SLOTS, collate_graph_batch  # noqa: E402


def _make_tiny_cfg() -> ModelConfig:
    return ModelConfig(
        vocab_size=256,
        max_seq_len=128,
        d_model=64,
        n_layers=6,
        n_heads=4,
        n_kv_heads=2,
        d_ff=128,
        d_ctx=32,
        d_sym=32,
        n_sym_slots=8,
        n_sym_iters=2,
        cross_attn_layers=(2, 5),
    )


def test_a_v1_small_exact_parameter_count() -> None:
    cfg = ModelConfig.v1_small()
    with torch.device("meta"):
        model = CompilerAwareCodeModel(cfg)
    params = model.count_parameters(unique_only=True)
    assert 350_000_000 <= params <= 395_000_000, f"Expected ~370M params, got {params:,}"


def test_b_training_forward_with_aux_heads_and_compiler_graph() -> None:
    cfg = _make_tiny_cfg()
    model = CompilerAwareCodeModel(cfg)
    model.train()

    B, T, N = 2, 16, 12
    input_ids = torch.randint(0, cfg.vocab_size, (B, T))
    node_kinds = torch.randint(0, cfg.n_node_kinds, (B, N))
    node_status = torch.randint(0, cfg.n_status_kinds, (B, N))
    node_name_emb = torch.randn(B, N, cfg.d_model)
    lang_ext_feats = torch.randn(B, N, cfg.n_lang_ext_feats)
    edge_types = torch.randint(0, cfg.n_edge_kinds, (B, N, N))

    out = model(
        input_ids=input_ids,
        node_kinds=node_kinds,
        node_status=node_status,
        node_name_emb=node_name_emb,
        lang_ext_feats=lang_ext_feats,
        edge_types=edge_types,
        return_aux=True,
    )

    loss = (
        out["logits"].mean()
        + out["epistemic_logits"].mean()
        + out["type_logits"].mean()
        + out["ast_role_logits"].mean()
        + out["symbol_pointer_logits"].mean()
        + out["diag_risk_logits"].mean()
        + out["failure_route_logits"].mean()
    )
    loss.backward()
    assert model.tok_emb.weight.grad is not None


def test_c_incremental_kv_cached_cpu_decoding_latency() -> None:
    cfg = _make_tiny_cfg()
    model = CompilerAwareCodeModel(cfg)
    model.eval()

    prompt = torch.randint(0, cfg.vocab_size, (1, 16))
    with torch.no_grad():
        prefill = model(input_ids=prompt, use_cache=True)
        past_kvs = prefill["past_key_values"]

        # Verify KV cache matches full uncached forward on next token
        next_tok = torch.randint(0, cfg.vocab_size, (1, 1))
        step_out = model(input_ids=next_tok, past_key_values=past_kvs, use_cache=True)
        full_out = model(input_ids=torch.cat([prompt, next_tok], dim=1), use_cache=False)
        assert torch.allclose(step_out["logits"][:, -1, :], full_out["logits"][:, -1, :], atol=1e-4)

        # Measure 1-token incremental decode latency
        t0 = time.perf_counter()
        kvs = step_out["past_key_values"]
        for _ in range(20):
            tok = torch.randint(0, cfg.vocab_size, (1, 1))
            res = model(input_ids=tok, past_key_values=kvs, use_cache=True)
            kvs = res["past_key_values"]
        ms_per_tok = ((time.perf_counter() - t0) * 1000.0) / 20.0
        print(f"\n[CPU KV-Cache] 1-token decode latency: {ms_per_tok:.3f} ms/token")
        assert ms_per_tok < 50.0


def test_d_zero_init_gamma_equivalence() -> None:
    cfg = _make_tiny_cfg()
    model = CompilerAwareCodeModel(cfg)
    model.eval()

    B, T, N = 1, 12, 8
    input_ids = torch.randint(0, cfg.vocab_size, (B, T))
    node_kinds = torch.randint(0, cfg.n_node_kinds, (B, N))
    node_status = torch.randint(0, cfg.n_status_kinds, (B, N))
    node_name_emb = torch.randn(B, N, cfg.d_model)
    lang_ext_feats = torch.randn(B, N, cfg.n_lang_ext_feats)

    with torch.no_grad():
        out_without = model(input_ids=input_ids)
        out_with = model(
            input_ids=input_ids,
            node_kinds=node_kinds,
            node_status=node_status,
            node_name_emb=node_name_emb,
            lang_ext_feats=lang_ext_feats,
        )
    assert torch.allclose(out_without["logits"], out_with["logits"], atol=1e-5)


def test_e_graph_to_tensor_collator_and_50_line_smoke() -> None:
    fifty_lines = "\n".join(
        [
            "#include <vector>",
            "#include <string>",
            "namespace app {",
            "struct Item { int id; double weight; };",
            "int compute_score(const std::vector<Item>& items) {",
            "    int total = 0;",
        ]
        + [f"    int v{i} = {i}; total += v{i};" for i in range(40)]
        + [
            "    return total;",
            "}",
            "} // namespace app",
            "int main() { return 0; }",
        ]
    )
    assert len(fifty_lines.splitlines()) == 50

    vocab = {0: "<|code|>", 1: "total", 2: "}", 3: ";", 4: "comp", 5: "ute_score"}
    with PersistentPrefixExtractor() as ext:
        guard = TwoTierCompilerGuard(
            id_to_token=vocab,
            vocab_size=len(vocab),
            tier2_extractor=lambda b: ext.extract_bytes(b, boundary=len(b), virtual_filename="smoke50.cpp"),
        )
        raw = fifty_lines.encode("utf-8")
        # Cold parse to build preamble
        env_cold = guard.refresh_tier2(raw[: len(raw) // 2])
        # Warm preamble-cached checkpoint refresh
        env_warm = guard.refresh_tier2(raw[: len(raw) - 10])

        batch = collate_graph_batch([env_cold, env_warm], d_model=64)
        assert batch["node_kinds"].shape == (2, N_MAX_NODES)
        assert batch["node_status"].shape == (2, N_MAX_NODES)
        assert batch["node_name_emb"].shape == (2, N_MAX_NODES, 64)
        assert batch["lang_ext_feats"].shape == (2, N_MAX_NODES, 32)
        assert batch["node_mask"].shape == (2, N_MAX_NODES)

        # Tier-1 mask latency check
        guard.tier1.step_token_text("<|code|>")
        logits = torch.zeros(len(vocab))
        for _ in range(20):
            _ = guard.apply_tier1_mask(logits)

        avg_t1_ms = sum(guard.tier1_latencies_ms) / len(guard.tier1_latencies_ms)
        warm_t2_ms = guard.tier2_latencies_ms[-1]
        peak_rss_mb = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0

        print(
            f"\n[50-Line C++20 Smoke] Tier-1 avg: {avg_t1_ms:.4f} ms | "
            f"Tier-2 warm refresh: {warm_t2_ms:.2f} ms | Peak RSS: {peak_rss_mb:.1f} MB"
        )
        assert avg_t1_ms < 1.0
        assert "compute_score" in guard.trie.symbols


def test_f_two_scope_project_oop_and_local_tu_encoding(tmp_path: Path) -> None:
    hpp = tmp_path / "user_repo.hpp"
    hpp.write_text(
        "#pragma once\n"
        "#include <optional>\n"
        "#include <string>\n"
        "class IUserRepository {\n"
        "public:\n"
        "    virtual ~IUserRepository() = default;\n"
        "    virtual std::optional<std::string> find_by_id(int id) const = 0;\n"
        "};\n",
        encoding="utf-8",
    )
    cmake = tmp_path / "CMakeLists.txt"
    cmake.write_text(
        "add_library(user_repo STATIC sqlite_user_repo.cpp)\n"
        "target_link_libraries(user_repo PUBLIC SQLite::SQLite3)\n",
        encoding="utf-8",
    )
    cpp = tmp_path / "sqlite_user_repo.cpp"
    cpp_src = (
        '#include "user_repo.hpp"\n'
        "#include <memory>\n"
        "class SqliteUserRepository : public IUserRepository {\n"
        "public:\n"
        "    std::optional<std::string> find_by_id(int id) const override {\n"
        "        return std::nullopt;\n"
        "    }\n"
        "private:\n"
        "    std::unique_ptr<int> handle_;\n"
        "};\n"
    )
    cpp.write_text(cpp_src, encoding="utf-8")

    proj_graph = extract_project_oop_graph([hpp], cmake_path=cmake)
    assert "user_repo" in proj_graph["cmake_targets"]
    assert any(n["kind"] == "PureVirtualInterface" and n["name"] == "IUserRepository" for n in proj_graph["nodes"])

    local_env = extract_prefix_context(
        cpp, boundary=len(cpp_src.encode("utf-8")), boundary_mode="bytes", extra_flags=[f"-I{tmp_path}"]
    )
    batch = collate_graph_batch([local_env], d_model=64, project_oop_graphs=[proj_graph])
    assert batch["node_kinds"].shape == (1, PROJECT_OOP_SLOTS + LOCAL_TU_SLOTS)
    # Project OOP slots [0..127] have valid non-masked nodes
    assert (~batch["node_mask"][0, :PROJECT_OOP_SLOTS]).any()
    assert (batch["node_kinds"][0, :PROJECT_OOP_SLOTS] == KIND_TO_ID["PureVirtualInterface"]).any()
    # Local TU slots [128..255] have valid non-masked nodes with scope flag == 1.0
    local_valid = ~batch["node_mask"][0, PROJECT_OOP_SLOTS:]
    assert local_valid.any()
    assert torch.all(batch["lang_ext_feats"][0, PROJECT_OOP_SLOTS:][local_valid, 11] == 1.0)
