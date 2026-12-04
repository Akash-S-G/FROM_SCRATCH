"""Streaming IterableDataset combining local .pt shards and HuggingFace streaming corpora."""

from __future__ import annotations

import os
import sys
from pathlib import Path
from typing import Any, Iterator, Optional

import torch
from tokenizers import Tokenizer
from torch.utils.data import IterableDataset

sys.path.insert(0, str(Path(__file__).resolve().parent))
from shard_io import load_zst_pt  # noqa: E402


class StreamingCppDataset(IterableDataset):
    """Streams C++20/CMake/STEM sequences on-the-fly without downloading full HF datasets to disk."""

    def __init__(
        self,
        tokenizer_path: Path,
        seq_len: int = 512,
        local_shards_dir: Optional[Path] = None,
        stream_fineweb: bool = False,
        stream_starcoder: bool = False,
        fineweb_min_score: float = 3.0,
        hf_token: Optional[str] = None,
        custom_text_iter: Optional[Iterator[str]] = None,
    ) -> None:
        super().__init__()
        self.tokenizer = Tokenizer.from_file(str(tokenizer_path))
        self.seq_len = seq_len
        self.local_shards_dir = local_shards_dir
        self.stream_fineweb = stream_fineweb
        self.stream_starcoder = stream_starcoder
        self.fineweb_min_score = fineweb_min_score
        self.hf_token = hf_token or os.environ.get("HF_TOKEN")
        self.custom_text_iter = custom_text_iter

    def _chunk_ids(self, ids: list[int], source_tag: str) -> Iterator[dict[str, Any]]:
        step = self.seq_len
        for start in range(0, len(ids) - 1, step):
            window = ids[start : start + self.seq_len + 1]
            if len(window) < 2:
                continue
            inp = window[:-1]
            tgt = window[1:]
            if len(inp) < self.seq_len:
                pad_n = self.seq_len - len(inp)
                inp = inp + [0] * pad_n
                tgt = tgt + [-100] * pad_n
            yield {
                "input_ids": torch.tensor(inp, dtype=torch.long),
                "target_ids": torch.tensor(tgt, dtype=torch.long),
                "source": source_tag,
            }

    def _iter_local_shards(self) -> Iterator[dict[str, Any]]:
        if not self.local_shards_dir or not self.local_shards_dir.exists():
            return
        for shard_path in sorted(self.local_shards_dir.rglob("*.pt*")):
            if shard_path.suffix not in (".pt", ".zst"):
                continue
            records = load_zst_pt(shard_path)
            for rec in records:
                if "token_ids" in rec:
                    tids = rec["token_ids"].tolist() if isinstance(rec["token_ids"], torch.Tensor) else rec["token_ids"]
                    yield from self._chunk_ids(tids, f"shard:{shard_path.name}")
                elif "source_code" in rec and rec["source_code"]:
                    ids = self.tokenizer.encode(rec["source_code"]).ids
                    yield from self._chunk_ids(ids, f"shard:{shard_path.name}")

    def _iter_hf_fineweb(self) -> Iterator[dict[str, Any]]:
        if not self.stream_fineweb:
            return
        from datasets import load_dataset  # type: ignore

        ds = load_dataset("HuggingFaceFW/fineweb-edu", name="sample-10BT", split="train", streaming=True)
        for row in ds:
            if float(row.get("score", 0.0)) < self.fineweb_min_score:
                continue
            ids = self.tokenizer.encode(row["text"]).ids
            yield from self._chunk_ids(ids, "hf:fineweb-edu")

    def _iter_hf_starcoder(self) -> Iterator[dict[str, Any]]:
        if not self.stream_starcoder or not self.hf_token:
            return
        from datasets import load_dataset  # type: ignore

        for subset in ("cpp", "cmake"):
            ds = load_dataset(
                "bigcode/starcoderdata",
                data_dir=subset,
                split="train",
                streaming=True,
                token=self.hf_token,
            )
            tag = "<|deps_build|>\n" if subset == "cmake" else "<|code|>\n"
            for row in ds:
                text = tag + row.get("content", "")
                ids = self.tokenizer.encode(text).ids
                yield from self._chunk_ids(ids, f"hf:starcoderdata/{subset}")

    def __iter__(self) -> Iterator[dict[str, Any]]:
        # Interleave/stream local shards, custom stream, fineweb-edu, and starcoderdata
        yield from self._iter_local_shards()
        if self.custom_text_iter is not None:
            for txt in self.custom_text_iter:
                yield from self._chunk_ids(self.tokenizer.encode(txt).ids, "custom_stream")
        yield from self._iter_hf_fineweb()
        yield from self._iter_hf_starcoder()
