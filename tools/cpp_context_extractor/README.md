# C++20 Prefix-Causal Context Extractor (`tools/cpp_context_extractor/`)

Standalone prototype using `libclang` (via Python `ctypes`) that extracts structured C++20 program state strictly from a prefix `[0, t)` and emits JSON conforming to `docs/08_PROGRAM_REPRESENTATION.md`.

## Toolchain Status

- **Installed locally:** `Ubuntu clang version 18.1.3`, `lld-18 18.1.3`, `libclang1-18` (`18.1.3`).
- **Target engine version:** `Clang 23.1.7` (per `D-011` in `docs/25_ARCHITECTURE_AND_REQUIREMENTS_DECISION_REGISTER.md`). Upgrading/building `Clang 23.1.7` is required before deploying the final 23.1.7 in-process engine; this prototype runs against the locally installed `libclang-18` and supports persistent in-process reparsing with `CXTranslationUnit_PrecompiledPreamble`.

## Usage

```bash
python3 tools/cpp_context_extractor/extract_context.py path/to/file.cpp -t 120 --boundary-mode bytes
python3 tools/cpp_context_extractor/extract_context.py path/to/file.cpp -t 25 --boundary-mode tokens
```

In-process persistent mode (with precompiled header preambles) is exposed via `PersistentPrefixExtractor` in `extract_context.py`.

## Running the Prefix-Leakage Unit Tests

```bash
pytest tools/cpp_context_extractor/test_prefix_leakage.py -v
```
