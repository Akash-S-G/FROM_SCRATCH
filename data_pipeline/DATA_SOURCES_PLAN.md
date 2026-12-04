# Candidate Permissive-License C++20 Data Sources Plan

**Status:** Proposal for owner review before bulk downloading  
**Target Schema:** `docs/13_DATASET_SPECIFICATION.md` (`v0.1`)  
**Governance Rules:** `docs/14_DATA_QUALITY_AND_GOVERNANCE.md`

## 1. Licensing Policy

Only repositories and datasets with verified permissive SPDX licenses are eligible for ingestion:
- `MIT`
- `Apache-2.0`
- `BSD-2-Clause`, `BSD-3-Clause`
- `BSL-1.0` (Boost Software License)
- `ISC`, `Unlicense`, `0BSD`, `CC0-1.0`

Copyleft (`GPL-*`, `AGPL-*`), proprietary, or missing/ambiguous licenses are rejected automatically by `data_pipeline/license_audit.py`.

## 2. Candidate Sources by Capability Domain

### A. Production Software Engineering & CMake Multi-File C++20
| Candidate Source | License | Domain / Value | Notes |
|---|---|---|---|
| `nlohmann/json` | `MIT` | Modern C++20/17 header/CMake library, concepts, tests | Clean CMake + Catch2/CTest structure |
| `fmtlib/fmt` | `MIT` | Formatting library, `constexpr`, C++20 `std::format` idioms | High test coverage |
| `gabime/spdlog` | `MIT` | Multi-file logging library, CMake targets, threading | Good systems/production idioms |
| `chriskohlhoff/asio` | `BSL-1.0` | Networking, async I/O, C++20 coroutines | Strong systems/concurrency patterns |
| `yhirose/cpp-httplib` | `MIT` | HTTP/REST server & client patterns, CMake | Useful for REST API scaffolding |
| `Neargye/magic_enum` | `MIT` | C++17/20 compile-time reflection & `constexpr` | Template & concept idioms |
| `catchorg/Catch2` | `BSL-1.0` | Unit-test framework & CMake integration | Test-authoring idioms |

### B. Systems Programming & Concurrency
| Candidate Source | License | Domain / Value | Notes |
|---|---|---|---|
| `cameron314/concurrentqueue` | `BSD-2-Clause` | Lock-free queues, atomics, memory ordering | Needs sanitizer checks |
| `facebook/folly` | `Apache-2.0` | High-performance systems C++, coroutines, arenas | Filter for self-contained modules |
| `abseil/abseil-cpp` | `Apache-2.0` | Containers, strings, synchronization, CMake | Well-tested production C++ |
| `google/benchmark` | `Apache-2.0` | Microbenchmarking & performance constraints | Useful for complexity/perf tasks |

### C. Algorithmic & Data Structures
| Candidate Source | License | Domain / Value | Notes |
|---|---|---|---|
| `TheAlgorithms/C-Plus-Plus` | `MIT` | Classic algorithms & data structures | Requires strict Clang C++20 + test validation; filter out weak implementations |
| `atcoder/ac-library` | `CC0-1.0` | Clean competitive/algorithmic C++ library | High correctness, strong templates |
| `ericniebler/range-v3` | `BSL-1.0` | C++20 ranges/concepts foundations | Rich template/concept examples |

### D. Compiler & Language Semantics
| Candidate Source | License | Domain / Value | Notes |
|---|---|---|---|
| `llvm/llvm-project` (`clang/test/SemaCXX`, `clang/test/CXX`) | `Apache-2.0 WITH LLVM-exception` | Official C++20 semantic/diagnostic test cases | Verify `LLVM-exception` SPDX handling before bulk import |
| `gcc-mirror/gcc` | *(Excluded by default)* | `GPL-3.0` | **Excluded** due to copyleft license policy |

## 3. Pre-Download Checklist

1. Confirm commit SHA, retrieval date, and exact SPDX license per repository.
2. Exclude benchmark tasks (`benchmarks/seed_v0/`) from training splits via normalized hash + shingle deduplication.
3. Run `data_pipeline/ingest.py` with Clang C++20 validation before promoting any batch from `unreviewed` to `mechanically_validated`.
