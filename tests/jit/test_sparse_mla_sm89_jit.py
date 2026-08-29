from pathlib import Path

import torch

from flashinfer.jit import core as jit_core
from flashinfer.jit import mla
from flashinfer.mla import _core as mla_core
from flashinfer.mla import _sparse_mla_sm120
from flashinfer.mla import _sparse_mla_sm120_cache


def test_sparse_mla_jit_keeps_exact_sm89_and_sm12x(monkeypatch) -> None:
    monkeypatch.setattr(
        jit_core.current_compilation_context,
        "TARGET_CUDA_ARCHS",
        {(8, 9), (8, 6), (10, 0), (12, 0), (12, "1a")},
    )
    monkeypatch.setattr(
        jit_core.current_compilation_context,
        "COMMON_NVCC_FLAGS",
        ["-std=c++17"],
    )

    spec = mla.gen_sparse_mla_sm120_module()

    assert spec.name == "sparse_mla_sm120_glm_nope"
    assert "-gencode=arch=compute_89,code=sm_89" in spec.extra_cuda_cflags
    assert "-gencode=arch=compute_120,code=sm_120" in spec.extra_cuda_cflags
    assert "-gencode=arch=compute_121a,code=sm_121a" in spec.extra_cuda_cflags
    assert "-gencode=arch=compute_86,code=sm_86" not in spec.extra_cuda_cflags
    assert "-gencode=arch=compute_100,code=sm_100" not in spec.extra_cuda_cflags
    assert "-DSPARSE_MLA_FORCE_SM89_PRIMS=1" not in spec.extra_cuda_cflags


def test_sparse_mla_jit_force_sm89_prims_gets_distinct_module(monkeypatch) -> None:
    monkeypatch.setattr(
        jit_core.current_compilation_context,
        "TARGET_CUDA_ARCHS",
        {(8, "9")},
    )
    monkeypatch.setattr(
        jit_core.current_compilation_context,
        "COMMON_NVCC_FLAGS",
        [],
    )
    monkeypatch.setenv("FLASHINFER_SPARSE_MLA_FORCE_SM89_PRIMS", "1")

    spec = mla.gen_sparse_mla_sm120_module()

    assert spec.name == "sparse_mla_sm120_glm_nope_sm89_prims"
    assert "-gencode=arch=compute_89,code=sm_89" in spec.extra_cuda_cflags
    assert "-DSPARSE_MLA_FORCE_SM89_PRIMS=1" in spec.extra_cuda_cflags


def test_sparse_mla_jit_rejects_non_sm89_8x(monkeypatch) -> None:
    monkeypatch.setattr(
        jit_core.current_compilation_context,
        "TARGET_CUDA_ARCHS",
        {(8, 0), (8, 6), (10, 0)},
    )

    try:
        mla.gen_sparse_mla_sm120_module()
    except RuntimeError as exc:
        assert "SM89/SM12x" in str(exc)
    else:
        raise AssertionError("expected sparse MLA JIT to reject non-SM89 8.x")


def test_dsv4_sparse_backend_resolver_accepts_sm89(monkeypatch) -> None:
    monkeypatch.setattr(mla_core, "get_compute_capability", lambda _device: (8, 9))

    assert mla_core._resolve_dsv4_sparse_mla_backend(torch.device("cuda")) == "sparse"
    assert (
        mla_core._resolve_dsv4_sparse_mla_backend(torch.device("cuda"), "sparse")
        == "sparse"
    )


def test_generic_sparse_mla_auto_backend_accepts_sm89(monkeypatch) -> None:
    monkeypatch.setattr(mla_core, "get_compute_capability", lambda _device: (8, 9))

    assert (
        mla_core._resolve_mla_backend_for_device(
            torch.device("cuda"), "auto", sparse_mla_top_k=2176
        )
        == "sparse"
    )


def test_sparse_mla_public_helpers_advertise_sm89() -> None:
    assert _sparse_mla_sm120._sparse_mla_sm120_paged_attention._supported_ccs == {
        89,
        120,
        121,
    }
    assert _sparse_mla_sm120.sparse_mla_sm120_decode_dsv3_2._supported_ccs == {
        89,
        120,
        121,
    }
    assert _sparse_mla_sm120.sparse_mla_sm120_decode_dsv4._supported_ccs == {
        89,
        120,
        121,
    }
    assert _sparse_mla_sm120_cache.glm_nope_quantize_and_cache._supported_ccs == {
        89,
        120,
        121,
    }


def test_sparse_mla_sm89_primitives_are_guarded() -> None:
    repo_root = Path(__file__).resolve().parents[2]
    common = (
        repo_root / "include/flashinfer/attention/sparse_mla_sm120/arch/common.cuh"
    ).read_text()
    mma = (
        repo_root / "include/flashinfer/attention/sparse_mla_sm120/arch/mma_sm120.cuh"
    ).read_text()
    cp_async = (
        repo_root / "include/flashinfer/attention/sparse_mla_sm120/arch/cp_async.cuh"
    ).read_text()

    assert "SPARSE_MLA_FORCE_SM89_PRIMS" in common
    assert "mma.sync.aligned.kind::mxf8f6f4.block_scale" in mma
    assert "multiply_ue8m0" in mma
    assert "cp.async.bulk.shared::cta.global.mbarrier" in cp_async
    assert "cp.async.mbarrier.arrive.noinc.shared::cta.b64" in cp_async
