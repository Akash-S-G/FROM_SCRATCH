"""Unit tests verifying prefix-causality (no future-token leakage) and schema conformance."""

from __future__ import annotations

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from extract_context import PersistentPrefixExtractor, extract_prefix_context  # noqa: E402


SAMPLE_A = """\
#include <vector>

template <typename T>
concept Numeric = requires(T a, T b) { a + b; };

int add(int a, int b) {
    int sum = a + b;
    return sum;
}

int future_func(int x) {
    return x * 2;
}
"""

# Identical up to `int sum = a + b;\n`, completely different afterwards (including errors & new types)
SAMPLE_B = """\
#include <vector>

template <typename T>
concept Numeric = requires(T a, T b) { a + b; };

int add(int a, int b) {
    int sum = a + b;
    TotallyUnknownType broken_after_boundary = "bad";
    return 999999;
}

struct PostBoundaryStruct { double z; };
"""


def test_byte_boundary_no_future_leakage(tmp_path: Path) -> None:
    marker = "    int sum = a + b;\n"
    t = SAMPLE_A.encode("utf-8").index(marker.encode("utf-8")) + len(marker.encode("utf-8"))

    file_a = tmp_path / "unit.cpp"
    file_b = tmp_path / "unit.cpp"

    file_a.write_text(SAMPLE_A, encoding="utf-8")
    out_a = json.dumps(
        extract_prefix_context(file_a, boundary=t, boundary_mode="bytes", virtual_filename="unit.cpp"),
        sort_keys=False,
    )

    file_b.write_text(SAMPLE_B, encoding="utf-8")
    out_b = json.dumps(
        extract_prefix_context(file_b, boundary=t, boundary_mode="bytes", virtual_filename="unit.cpp"),
        sort_keys=False,
    )

    assert out_a == out_b, "Modifying bytes strictly after t must yield byte-identical extracted context"


def test_token_boundary_no_future_leakage(tmp_path: Path) -> None:
    # Choose a token boundary inside `add`: after `int sum = a + b ;`
    # Tokens before `return` are identical between SAMPLE_A and SAMPLE_B.
    file_a = tmp_path / "a.cpp"
    file_b = tmp_path / "b.cpp"
    file_a.write_text(SAMPLE_A, encoding="utf-8")
    file_b.write_text(SAMPLE_B, encoding="utf-8")

    # 35 tokens lands cleanly inside the shared prefix of `add`
    t_tokens = 35
    out_a = json.dumps(
        extract_prefix_context(file_a, boundary=t_tokens, boundary_mode="tokens", virtual_filename="unit.cpp"),
        sort_keys=False,
    )
    out_b = json.dumps(
        extract_prefix_context(file_b, boundary=t_tokens, boundary_mode="tokens", virtual_filename="unit.cpp"),
        sort_keys=False,
    )

    assert out_a == out_b, "Modifying tokens strictly after token boundary t must yield byte-identical context"


def test_schema_and_explicit_statuses(tmp_path: Path) -> None:
    src = """\
int helper(int v) { return v + 1; }
int main() {
    int x = helper(41);
    int y = missing_symbol(x);
    return y
"""
    f = tmp_path / "status_test.cpp"
    f.write_text(src, encoding="utf-8")

    # Truncate right before the final newline so it's an incomplete prefix with missing ';' and '}'
    raw = f.read_bytes()
    result = extract_prefix_context(f, boundary=len(raw) - 1, boundary_mode="bytes", virtual_filename="status_test.cpp")

    for key in ("source_revision", "prefix_token_end", "analysis_timestamp", "is_stale", "analysis_completeness", "context"):
        assert key in result

    ctx = result["context"]
    for key in (
        "schema_version",
        "language",
        "language_version",
        "toolchain",
        "declarations",
        "references",
        "scopes",
        "types",
        "diagnostics",
        "unknowns",
    ):
        assert key in ctx

    assert ctx["language"] == "cpp"
    assert ctx["language_version"] == "c++20"
    assert any(d["resolution_status"] == "resolved" for d in ctx["declarations"])
    assert any(r["resolution_status"] == "resolved" for r in ctx["references"])
    assert any(r["resolution_status"] == "unresolved" for r in ctx["references"])
    assert any(d["is_incomplete_prefix_artifact"] is True for d in ctx["diagnostics"])
    assert any(u["status"] in ("unresolved", "incomplete_prefix_artifact") for u in ctx["unknowns"])

    # Verify explicit stale mode
    stale_res = extract_prefix_context(f, boundary=len(raw) - 1, boundary_mode="bytes", stale=True, virtual_filename="status_test.cpp")
    assert stale_res["is_stale"] is True
    assert stale_res["analysis_completeness"] == "stale"
    assert all(d["resolution_status"] == "stale" for d in stale_res["context"]["declarations"])


def test_persistent_preamble_reparse_no_leakage() -> None:
    marker = "    int sum = a + b;\n"
    raw_a = SAMPLE_A.encode("utf-8")
    raw_b = SAMPLE_B.encode("utf-8")
    t = raw_a.index(marker.encode("utf-8")) + len(marker.encode("utf-8"))

    with PersistentPrefixExtractor() as ext:
        # Warm up preamble on a shorter prefix, then reparse on SAMPLE_A and SAMPLE_B at t
        _ = ext.extract_bytes(raw_a, boundary=25, boundary_mode="bytes", virtual_filename="unit.cpp")
        out_a = json.dumps(
            ext.extract_bytes(raw_a, boundary=t, boundary_mode="bytes", virtual_filename="unit.cpp"),
            sort_keys=False,
        )
        out_b = json.dumps(
            ext.extract_bytes(raw_b, boundary=t, boundary_mode="bytes", virtual_filename="unit.cpp"),
            sort_keys=False,
        )
    assert out_a == out_b, "Persistent in-process reparse must produce byte-identical output for edits after t"


def test_oop_relations_extraction(tmp_path: Path) -> None:
    oop_src = """\
#include <memory>

class IRepo {
public:
    virtual ~IRepo() = default;
    virtual int count() const = 0;
};

class MemRepo : public IRepo {
public:
    int count() const override { return 0; }
private:
    std::unique_ptr<int> state_;
};
"""
    f = tmp_path / "oop.cpp"
    f.write_text(oop_src, encoding="utf-8")
    res = extract_prefix_context(f, boundary=len(oop_src.encode("utf-8")), boundary_mode="bytes", virtual_filename="oop.cpp")
    edge_types = {r["edge_type"] for r in res["context"]["oop_relations"]}
    assert {"include_dep", "inherits", "virtual_pure", "overrides", "member_field", "ownership_wrapper"}.issubset(edge_types)
