#!/usr/bin/env python3
"""Custom C++20 + CMake Byte-Level BPE tokenizer trainer (49,152 vocab, 64 reserved control tokens)."""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Iterable

from tokenizers import Regex, Tokenizer, decoders, models, pre_tokenizers, trainers

BASE_CONTROL_TOKENS: tuple[str, ...] = (
    "<|pad|>",
    "<|bos|>",
    "<|eos|>",
    "<|unk|>",
    "<|task|>",
    "<|constraints|>",
    "<|unknowns|>",
    "<|domain_model|>",
    "<|oop_arch|>",
    "<|deps_build|>",
    "<|design|>",
    "<|deps|>",
    "<|interfaces|>",
    "<|plan|>",
    "<|headers|>",
    "<|impl|>",
    "<|tests_verify|>",
    "<|file_start|>",
    "<|file_end|>",
    "<|code|>",
    "<|compiler_ckpt|>",
    "<|verify|>",
    "<|gather|>",
    "<|retrieve|>",
    "<|repair_route|>",
    "<|clarify|>",
    "<|RESOLVED|>",
    "<|UNRESOLVED|>",
    "<|STALE|>",
    "<|UNKNOWN|>",
)


def build_reserved_tokens(total_reserved: int = 64) -> list[str]:
    tokens = list(BASE_CONTROL_TOKENS)
    while len(tokens) < total_reserved:
        tokens.append(f"<|ctrl_{len(tokens):03d}|>")
    return tokens[:total_reserved]


RESERVED_CONTROL_TOKENS = build_reserved_tokens(64)

CPP20_OPERATORS: tuple[str, ...] = (
    "<=>", "::", "->*", "->", "<<=", ">>=", "<<", ">>",
    "<=", ">=", "==", "!=", "&&", "||", "+=", "-=",
    "*=", "/=", "%=", "&=", "|=", "^=", "++", "--", ".*", "...",
)

# Preserve C++20 multi-char operators as atomic pre-tokens before digit splitting & ByteLevel BPE
CPP20_OP_REGEX = (
    r"<=>|::|->\*|->|<<=|>>=|<<|>>|<=|>=|==|!=|&&|\|\||"
    r"\+=|-=|\*=|/=|%=|&=|\|=|\^=|\+\+|--|\.\*|\.\.\."
)


def train_cpp20_bpe_tokenizer(
    texts: Iterable[str],
    vocab_size: int = 49152,
    min_frequency: int = 2,
    save_path: str | Path | None = None,
) -> Tokenizer:
    """Train a Byte-Level BPE tokenizer with C++20 operator preservation and single-digit splitting."""
    tokenizer = Tokenizer(models.BPE(unk_token="<|unk|>"))
    tokenizer.pre_tokenizer = pre_tokenizers.Sequence(
        [
            pre_tokenizers.Split(pattern=Regex(CPP20_OP_REGEX), behavior="isolated"),
            pre_tokenizers.Digits(individual_digits=True),
            pre_tokenizers.ByteLevel(add_prefix_space=False),
        ]
    )
    tokenizer.decoder = decoders.ByteLevel()

    trainer = trainers.BpeTrainer(
        vocab_size=vocab_size,
        min_frequency=min_frequency,
        special_tokens=RESERVED_CONTROL_TOKENS,
        initial_alphabet=pre_tokenizers.ByteLevel.alphabet(),
    )
    tokenizer.train_from_iterator(texts, trainer=trainer)
    tokenizer.add_tokens(list(CPP20_OPERATORS))

    if save_path is not None:
        out = Path(save_path)
        out.parent.mkdir(parents=True, exist_ok=True)
        tokenizer.save(str(out))

    return tokenizer


def collect_repo_texts(root_dirs: list[Path]) -> list[str]:
    texts: list[str] = []
    for root in root_dirs:
        if not root.exists():
            continue
        for p in sorted(root.rglob("*")):
            if p.is_file() and (p.suffix in (".hpp", ".h", ".cpp", ".cc", ".json") or p.name == "CMakeLists.txt"):
                texts.append(p.read_text(encoding="utf-8", errors="replace"))
    return texts


def stream_corpus_texts(
    local_dirs: list[Path],
    fineweb_limit: int = 50000,
    starcoder_limit: int = 20000,
) -> Iterable[str]:
    """Stream texts from local repos + HuggingFaceFW/fineweb-edu + bigcode/starcoderdata with zero disk bloat."""
    import os

    for txt in collect_repo_texts(local_dirs):
        yield txt

    try:
        from datasets import load_dataset  # type: ignore
    except ImportError:
        return

    try:
        fw = load_dataset("HuggingFaceFW/fineweb-edu", name="sample-10BT", split="train", streaming=True)
        count = 0
        for row in fw:
            if float(row.get("score", 0.0)) < 3.0:
                continue
            yield row["text"]
            count += 1
            if count >= fineweb_limit:
                break
    except Exception:
        pass

    hf_token = os.environ.get("HF_TOKEN")
    if hf_token:
        for subset in ("cpp", "cmake"):
            try:
                sc = load_dataset(
                    "bigcode/starcoderdata",
                    data_dir=subset,
                    split="train",
                    streaming=True,
                    token=hf_token,
                )
                count = 0
                for row in sc:
                    yield row.get("content", "")
                    count += 1
                    if count >= starcoder_limit:
                        break
            except Exception:
                continue


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Train custom C++20 BPE tokenizer")
    parser.add_argument(
        "--corpus-dir",
        action="append",
        default=["benchmarks/seed_v0/tasks"],
        help="Directory to scan for C++20/CMake training files",
    )
    parser.add_argument("--stream-corpus", action="store_true", help="Stream fineweb-edu + starcoderdata into BPE trainer")
    parser.add_argument("--fineweb-limit", type=int, default=50000)
    parser.add_argument("--starcoder-limit", type=int, default=20000)
    parser.add_argument("--vocab-size", type=int, default=49152)
    parser.add_argument("--min-frequency", type=int, default=2)
    parser.add_argument("-o", "--output", default="tokenizer/cpp20_bpe.json")
    args = parser.parse_args(argv)

    dirs = [Path(d) for d in args.corpus_dir]
    texts = (
        stream_corpus_texts(dirs, fineweb_limit=args.fineweb_limit, starcoder_limit=args.starcoder_limit)
        if args.stream_corpus
        else collect_repo_texts(dirs)
    )
    tok = train_cpp20_bpe_tokenizer(
        texts=texts,
        vocab_size=args.vocab_size,
        min_frequency=args.min_frequency,
        save_path=args.output,
    )
    print(f"Trained tokenizer vocab_size={tok.get_vocab_size()} saved to {args.output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
