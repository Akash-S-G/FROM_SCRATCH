"""Tests for Stage A-C overfit sanity trainer on the 5 seed OOP traces."""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "training"))

from train_overfit_check import run_overfit_check  # noqa: E402


def test_stage_abc_overfit_check() -> None:
    res = run_overfit_check(stage_ab_steps=6, stage_c_steps=10, ctx_dropout_prob=0.25)
    assert res["num_examples"] == 5
    assert res["stage_ab_final_lm"] < res["stage_ab_initial_lm"]
    assert res["stage_c_final"]["L_LM"] < res["stage_ab_initial_lm"]

    # Verify per-layer |gamma| moved away from 0.0 during Stage C
    final_gammas = res["stage_c_final"]["abs_gamma"]
    assert any(g > 0.0 for g in final_gammas.values()), f"Expected non-zero |gamma| after Stage C, got {final_gammas}"
