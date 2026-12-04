#!/usr/bin/env python3
"""CPU weight-only INT8 / groupwise INT4 quantization for DecoderBlock linear layers.

Keeps RMSNorm, ProgramContextEncoder, SymbolicReasoningCore, and GatedCrossAttention
(including gamma gates) in higher precision (FP32) while quantizing DecoderBlock
attention (q/k/v/o_proj) and FFN (w_gate/w_up/w_down) linears.
"""

from __future__ import annotations

import argparse
import copy
import io
import resource
import sys
import time
from pathlib import Path
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "model"))

from architecture import CompilerAwareCodeModel, ModelConfig  # noqa: E402


class WeightOnlyQuantLinear(nn.Module):
    """Pure-PyTorch INT8 or groupwise INT4 weight-only Linear fallback."""

    def __init__(self, linear: nn.Linear, bits: int = 8, group_size: int = 32) -> None:
        super().__init__()
        self.in_features = linear.in_features
        self.out_features = linear.out_features
        self.bits = bits
        self.group_size = group_size

        w = linear.weight.detach().to(torch.float32)
        if bits == 8:
            scale = w.abs().amax(dim=1, keepdim=True).clamp(min=1e-8) / 127.0
            q = torch.round(w / scale).clamp(-127, 127).to(torch.int8)
            self.register_buffer("q_weight", q)
            self.register_buffer("scales", scale.to(torch.float16))
        elif bits == 4:
            # Groupwise symmetric INT4 packed 2 values per uint8 byte
            pad = (group_size - (self.in_features % group_size)) % group_size
            w_pad = F.pad(w, (0, pad)) if pad > 0 else w
            n_groups = w_pad.size(1) // group_size
            w_g = w_pad.view(self.out_features, n_groups, group_size)
            scales = w_g.abs().amax(dim=-1, keepdim=True).clamp(min=1e-8) / 7.0
            q_signed = torch.round(w_g / scales).clamp(-8, 7).to(torch.int8)  # [-8..7]
            q_u = (q_signed + 8).to(torch.uint8).view(self.out_features, -1)
            # Pack pairs along last dim
            if q_u.size(1) % 2 != 0:
                q_u = F.pad(q_u, (0, 1), value=8)
            packed = (q_u[:, 0::2] & 0x0F) | ((q_u[:, 1::2] & 0x0F) << 4)
            self.register_buffer("q_weight", packed)
            self.register_buffer("scales", scales.squeeze(-1).to(torch.float16))
        else:
            raise ValueError(f"Unsupported bits={bits}; expected 4 or 8")

        if linear.bias is not None:
            self.register_buffer("bias", linear.bias.detach().clone())
        else:
            self.bias = None

    def _dequantize(self, dtype: torch.dtype) -> torch.Tensor:
        if self.bits == 8:
            return self.q_weight.to(dtype) * self.scales.to(dtype)
        # Unpack INT4
        low = (self.q_weight & 0x0F).to(torch.int8) - 8
        high = ((self.q_weight >> 4) & 0x0F).to(torch.int8) - 8
        unpacked = torch.stack([low, high], dim=-1).view(self.out_features, -1)
        pad_cols = unpacked.size(1)
        n_groups = self.scales.size(1)
        w_g = unpacked[:, : n_groups * self.group_size].view(self.out_features, n_groups, self.group_size)
        w = (w_g.to(dtype) * self.scales.unsqueeze(-1).to(dtype)).view(self.out_features, -1)
        return w[:, : self.in_features]

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        w = self._dequantize(x.dtype)
        return F.linear(x, w, self.bias)


def quantize_decoder_weights(model: CompilerAwareCodeModel, bits: int = 8) -> CompilerAwareCodeModel:
    """Quantize DecoderBlock attn (q/k/v/o_proj) and ffn (w_gate/w_up/w_down) linears only."""
    q_model = copy.deepcopy(model).eval()
    for blk in q_model.blocks:
        for attr in ("q_proj", "k_proj", "v_proj", "o_proj"):
            setattr(blk.attn, attr, WeightOnlyQuantLinear(getattr(blk.attn, attr), bits=bits))
        for attr in ("w_gate", "w_up", "w_down"):
            setattr(blk.ffn, attr, WeightOnlyQuantLinear(getattr(blk.ffn, attr), bits=bits))
    return q_model


def _state_size_mb(model: nn.Module) -> float:
    buf = io.BytesIO()
    torch.save(model.state_dict(), buf)
    return len(buf.getvalue()) / (1024.0 * 1024.0)


@torch.no_grad()
def _measure_kv_decode_ms(
    model: CompilerAwareCodeModel, prompt: torch.Tensor, steps: int = 16
) -> tuple[float, torch.Tensor]:
    model.eval()
    out = model(input_ids=prompt, use_cache=True)
    kvs = out["past_key_values"]
    first_logits = out["logits"][:, -1, :].clone()

    cur = torch.argmax(first_logits, dim=-1, keepdim=True)
    t0 = time.perf_counter()
    for _ in range(steps):
        res = model(input_ids=cur, past_key_values=kvs, use_cache=True)
        kvs = res["past_key_values"]
        cur = torch.argmax(res["logits"][:, -1, :], dim=-1, keepdim=True)
    ms_per_tok = ((time.perf_counter() - t0) * 1000.0) / float(steps)
    return ms_per_tok, first_logits


def benchmark_and_save_quantized(
    model: CompilerAwareCodeModel,
    out_path: Path,
    bits: int = 8,
) -> dict[str, Any]:
    prompt = torch.randint(0, model.cfg.vocab_size, (1, 12))
    fp32_mb = _state_size_mb(model)
    fp32_ms, fp32_logits = _measure_kv_decode_ms(model, prompt)

    q_model = quantize_decoder_weights(model, bits=bits)
    q_mb = _state_size_mb(q_model)
    q_ms, q_logits = _measure_kv_decode_ms(q_model, prompt)

    max_abs_diff = float((fp32_logits - q_logits).abs().max().item())
    cos_sim = float(F.cosine_similarity(fp32_logits, q_logits, dim=-1).mean().item())
    peak_rss_mb = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0

    out_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"bits": bits, "cfg": model.cfg, "model_state": q_model.state_dict()}, out_path)

    report = {
        "bits": bits,
        "fp32_size_mb": round(fp32_mb, 3),
        "quant_size_mb": round(q_mb, 3),
        "fp32_ms_per_token": round(fp32_ms, 3),
        "quant_ms_per_token": round(q_ms, 3),
        "peak_rss_mb": round(peak_rss_mb, 2),
        "logit_max_abs_diff": round(max_abs_diff, 5),
        "logit_cosine_similarity": round(cos_sim, 6),
        "artifact_path": str(out_path),
    }
    print(
        f"| Variant | Disk (MB) | Peak RSS (MB) | CPU Latency (ms/tok) | Logit Cosine |\n"
        f"|---|---:|---:|---:|---:|\n"
        f"| FP32 | {report['fp32_size_mb']:.3f} | {report['peak_rss_mb']:.1f} | {report['fp32_ms_per_token']:.3f} | 1.000000 |\n"
        f"| INT{bits} | {report['quant_size_mb']:.3f} | {report['peak_rss_mb']:.1f} | {report['quant_ms_per_token']:.3f} | {report['logit_cosine_similarity']:.6f} |"
    )
    return report


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Quantize DecoderBlock linears to INT8/INT4 for CPU")
    parser.add_argument("--checkpoint", default=None)
    parser.add_argument("--bits", type=int, choices=[4, 8], default=8)
    parser.add_argument("-o", "--output", default="deployment/model_int8.pt")
    args = parser.parse_args(argv)

    cfg = ModelConfig.v1_small()
    model = CompilerAwareCodeModel(cfg)
    if args.checkpoint and Path(args.checkpoint).exists():
        ckpt = torch.load(args.checkpoint, map_location="cpu", weights_only=False)
        model.load_state_dict(ckpt["model_state"])

    benchmark_and_save_quantized(model, Path(args.output), bits=args.bits)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
