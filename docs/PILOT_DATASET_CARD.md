# Pilot Dataset Card — C++20 OOP & Streaming Corpus

**Status:** Pilot v0.2 (Compact `uint16` + `zstd` shards populated on disk under `data/shards/*.pt.zst`)  
**Schema:** `docs/13_DATASET_SPECIFICATION.md` (`v0.1`) & `docs/08_PROGRAM_REPRESENTATION.md` (`v0.1`)  
**Governance:** `docs/14_DATA_QUALITY_AND_GOVERNANCE.md`

---

## 1. Overview & On-Disk Artifacts

| Artifact | Path | Size / Count | Notes |
|---|---|---|---|
| Raw Cloned Repositories | `data/raw_repos/` | 6 repositories | Permissive C++20 CMake repos (`--purge-raw` available to clone→extract→delete in `/tmp`) |
| Provenance Manifest | `data/manifests/pilot_manifest.json` | 6 repo records | Records URL, commit SHA, SPDX license, excluded paths, UTC retrieval date |
| Tokenizer | `tokenizer/cpp20_bpe.json` | 3.6 MB (`49,152` vocab) | Byte-Level BPE trained strictly on the 5-repo training split (`--stream-corpus` supported) |
| Training Shards | `data/shards/train_shard_000.pt.zst`, `train_shard_001.pt.zst` | **284,065 B** (~277 KB) | **17 module records**, **505,678 tokens** (5 train repos) |
| Validation Shard | `data/shards/val_shard_000.pt.zst` | **104,582 B** (~102 KB) | **4 module records**, **195,786 tokens** (1 held-out repo) |
| Shard Manifest | `data/shards/manifest.json` | 21 lines | Split summary, token/byte counts, and shard paths |

### Storage Efficiency (Pilot v0.1 → Pilot v0.2)
- **Pilot v0.1 (uncompressed `.pt`):** `222,454` tokens in `2,573,742` bytes (**`~1.16 MB` per 100k tokens**).
- **Pilot v0.2 (`uint16` + `zstd` `*.pt.zst`):** **`701,464` tokens** in **`388,647` bytes (~380 KB)** (**`0.055 MB` per 100k tokens**, ~21x smaller per token, with 3.15x more tokens extracted via nested CMake + module sub-traces).

---

## 2. Repository Provenance & License Audit

All repositories were audited against the permissive SPDX allowlist (`data_pipeline/license_audit.py`) and checked against `benchmarks/seed_v0/` normalized file SHA-256 hashes to prevent benchmark leakage.

| Repository | Upstream URL | Commit SHA | License | Split | Exclusions / Notes |
|---|---|---|---|---|---|
| `json` | `https://github.com/nlohmann/json.git` | `322063822f66533bb81ef8e938fd07e5f6394917` | `MIT` | `train` | `tests/thirdparty/imapdl` pruned (GPL test scripts) |
| `taskflow` | `https://github.com/taskflow/taskflow.git` | `9d9cea031a7f4c8ec97179668c34ee47378e5a99` | `MIT` | `train` | — |
| `Crow` | `https://github.com/CrowCpp/Crow.git` | `889e63399bd7872be76bf87c368126124974e748` | `BSD-3-Clause` | `train` | — |
| `CLI11` | `https://github.com/CLIUtils/CLI11.git` | `e0081476ab5ce61a4efc2d8e7f3196a9cb3f137f` | `BSD-3-Clause` | `train` | — |
| `Catch2` | `https://github.com/catchorg/Catch2.git` | `35d98071b9871d8be82c136e7e4f223be5261ffc` | `BSL-1.0` | `train` | — |
| `cpp-httplib` | `https://github.com/yhirose/cpp-httplib.git` | `4e6226d7afa686f1d132741cdfc2d618ff287201` | `MIT` | `val` | Held out by repository |

*Note:* `drogonframework/drogon-examples` failed the top-level `CMakeLists.txt` check during `fetch_pilot_corpus.py`; nested `CMakeLists.txt` discovery is now supported in `data_pipeline/repo_to_oop_trace.py` (`discover_cmake_subprojects`).

---

## 3. Compact Binary Shard Schema (`*.pt.zst`)

Each repository is processed via `data_pipeline/repo_to_oop_trace.py` (`convert_repo_to_oop_subtraces`) into structured lifecycle traces (`<|task|>` → `<|deps_build|>` → `<|oop_arch|>` → `<|headers|>` → `<|impl|>` → `<|tests_verify|>`, auto-populating `<|task|>` from `task.json`/`README*`), then packed by `data_pipeline/shard_io.py`:

- `project_id`: `str` (repository + module chunk ID, e.g. `Crow#mod0`)
- `token_ids`: `torch.uint16` (`2` bytes/token)
- `node_kinds`: `torch.uint8` (`[256]`, slots `0..127` Project OOP Graph + `128..255` Local TU prefix)
- `node_status`: `torch.uint8` (`[256]`)
- `lang_ext_feats`: `torch.float16` (`[256, 32]`)
- `node_mask`: `torch.bool` (`[256]`)
- `edges_coo`: `torch.uint16` (`[E, 3]` sparse `(src, dst, edge_type)` COO tuples)
- `aux_labels`: `torch.uint16` (`[5]`: `type_category_id`, `ast_role_id`, `diag_risk_id`, `resolved_decl_count`, `target_decl_idx`)

Raw `trace_text` and raw JSON dicts are omitted from `*.pt.zst` shards; `training/train_stage_abc.py` and `data_pipeline/stream_dataset.py` load `*.pt.zst` directly.

---

## 4. Additional Data Streams (Implemented, Ready to Scale)

1. **Streaming HuggingFace Corpora (`data_pipeline/stream_dataset.py` + `training/stream_trainer.py`):**
   - `HuggingFaceFW/fineweb-edu` (`sample-10BT`, `score >= 3.0`, streamed on-the-fly with zero disk bloat).
   - `bigcode/starcoderdata` (`cpp` + `cmake`, streamed on-the-fly when `HF_TOKEN` is set).
2. **Stream-Trained Tokenizer (`tokenizer/train_bpe.py --stream-corpus`):**
   - Streams `fineweb-edu` + `starcoderdata` + local repos into `tokenizer.train_from_iterator(...)` without storing raw text on disk.
3. **Clone → Extract → Delete (`data_pipeline/build_corpus.py --clone --purge-raw --with-repair-pairs`):**
   - Clones each of the 24 permissive `CANDIDATE_REPOS` into `/tmp`, extracts compact `*.pt.zst` shards + Clang bug-injection repair pairs (`data_pipeline/generate_repair_pairs.py`), and immediately deletes the temporary clone.
4. **Synthetic OOP Reasoning Importer (`data_pipeline/import_synthetic.py`):**
   - Validates and merges `reverse_oop`, `dpo_pairs`, `clarify`, and `refactor` JSONL into `data/shards/synthetic/` with Clang C++20 verification and `"source": "synthetic_verified"` provenance.

---

## 5. Reproducing & Running

```bash
# Clone -> Extract -> Delete 24 permissive repos into compact .pt.zst shards + repair pairs
python3 data_pipeline/build_corpus.py --clone --purge-raw --with-repair-pairs

# Stream-train tokenizer on fineweb-edu + starcoderdata + local repos
python3 tokenizer/train_bpe.py --stream-corpus --corpus-dir data/raw_repos

# Stream-train model while pulling fineweb-edu (+ starcoderdata if HF_TOKEN is set)
python3 training/stream_trainer.py --stream-fineweb --steps 1000 --amp bf16
```
