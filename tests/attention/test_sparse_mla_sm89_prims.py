"""Tests for sparse MLA SM89 primitive wiring."""

from __future__ import annotations

from pathlib import Path


_SPARSE_MLA_ROOT = (
    Path(__file__).resolve().parents[2]
    / "include/flashinfer/attention/sparse_mla_sm120"
)


def test_sm89_primitive_macro_is_defined() -> None:
    common = (_SPARSE_MLA_ROOT / "arch/common.cuh").read_text()

    assert "SPARSE_MLA_USE_SM89_PRIMS" in common
    assert "SPARSE_MLA_FORCE_SM89_PRIMS" in common


def test_block_scaled_mma_has_sm89_software_scale_branch() -> None:
    mma = (_SPARSE_MLA_ROOT / "arch/mma_sm120.cuh").read_text()

    assert "#if SPARSE_MLA_USE_SM89_PRIMS" in mma
    assert "mma_fp8_m16n8k32" in mma
    assert "fmaf" in mma
