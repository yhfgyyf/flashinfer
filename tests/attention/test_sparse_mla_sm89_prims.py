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


def test_sm89_async_copy_tracks_completion_with_mbarrier_noinc() -> None:
    cp_async = (_SPARSE_MLA_ROOT / "arch/cp_async.cuh").read_text()
    kv_io = (_SPARSE_MLA_ROOT / "common/kv_cache_io.cuh").read_text()
    barrier = (_SPARSE_MLA_ROOT / "arch/barrier.cuh").read_text()

    assert "cp.async.mbarrier.arrive.noinc" in cp_async
    assert "#if SPARSE_MLA_USE_SM89_PRIMS" in cp_async
    assert "cp_async_mbarrier_arrive_noinc(mbar)" in kv_io
    assert "mbarrier.test_wait.parity.shared.b64" in barrier


def test_sm89_mbarrier_full_counts_match_io_threads() -> None:
    dsv3_2 = (_SPARSE_MLA_ROOT / "decode_dsv3_2_kernel.cuh").read_text()
    dsv4 = (_SPARSE_MLA_ROOT / "decode_dsv4_kernel.cuh").read_text()
    prefill = (_SPARSE_MLA_ROOT / "prefill_kernel.cuh").read_text()

    assert "DSV3_2_IO_THREADS" in dsv3_2
    assert "DSV4_IO_THREADS" in dsv4
    assert "SPARSE_MLA_USE_SM89_PRIMS ? IO_THREADS : 1" in prefill


def test_sm89_prefill_excludes_setmaxnreg() -> None:
    prefill = (_SPARSE_MLA_ROOT / "prefill_kernel.cuh").read_text()

    assert prefill.count("setmaxnreg.") == 4
    assert prefill.count("#if !SPARSE_MLA_USE_SM89_PRIMS") >= 4


def test_decode_smem_budget_includes_static_smem() -> None:
    dsv3_2_host = (
        _SPARSE_MLA_ROOT.parents[3] / "csrc/sparse_mla_sm120_decode_dsv3_2.cu"
    ).read_text()
    dsv4_host = (
        _SPARSE_MLA_ROOT.parents[3] / "csrc/sparse_mla_sm120_decode_dsv4.cu"
    ).read_text()

    assert "DYN_SMEM_BYTES + HPB * DSV3_2_BI * (int)sizeof(bf16) <= 101376" in dsv3_2_host
    assert "DYN_SMEM_BYTES + HPB * DSV4_BI * (int)sizeof(bf16) <= 101376" in dsv4_host
