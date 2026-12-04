"""Unit tests for C++20 Byte-Level BPE tokenizer (operators, single digits, control tokens, round-trip)."""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "tokenizer"))

from train_bpe import RESERVED_CONTROL_TOKENS, collect_repo_texts, train_cpp20_bpe_tokenizer  # noqa: E402


def test_cpp20_bpe_round_trip_and_rules(tmp_path: Path) -> None:
    corpus = collect_repo_texts([ROOT / "benchmarks" / "seed_v0" / "tasks"])
    assert len(corpus) >= 10

    tok_path = tmp_path / "cpp20_bpe.json"
    tok = train_cpp20_bpe_tokenizer(corpus, vocab_size=49152, min_frequency=2, save_path=tok_path)
    assert tok_path.exists()

    # Check 64 reserved control tokens occupy IDs 0..63
    vocab = tok.get_vocab()
    for idx, ctrl in enumerate(RESERVED_CONTROL_TOKENS):
        assert vocab[ctrl] == idx

    # Verify C++20 operator preservation and single-digit splitting
    op_enc = tok.encode("auto cmp = a <=> b; std::vector<int> v; ptr->id = 2026;")
    assert "<=>" in op_enc.tokens
    assert "::" in op_enc.tokens
    assert "->" in op_enc.tokens
    for digit in ("2", "0", "2", "6"):
        assert digit in op_enc.tokens

    # Multi-file C++20 REST API + CMakeLists.txt round-trip
    sample = (
        "<|deps_build|>\n"
        "cmake_minimum_required(VERSION 3.20)\n"
        "target_link_libraries(layered_api PUBLIC nlohmann_json::nlohmann_json)\n"
        "<|headers|><|file_start|>include/repository.hpp\n"
        "class IUserRepository {\n"
        "public:\n"
        "    virtual ~IUserRepository() = default;\n"
        "    virtual int create(const std::string& name) = 0;\n"
        "};\n<|file_end|>\n"
        "<|impl|><|file_start|>src/router.cpp\n"
        'HttpResponse Router::dispatch(const HttpRequest& req) { return {200, "{}"}; }\n'
        "<|file_end|>"
    )
    encoded = tok.encode(sample)
    decoded = tok.decode(encoded.ids, skip_special_tokens=False)
    assert decoded == sample
