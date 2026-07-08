"""Tests for sparse MLA SM89 JIT opt-in wiring."""

from __future__ import annotations


def test_sparse_mla_jit_spec_targets_sm89(monkeypatch) -> None:
    monkeypatch.setenv("FLASHINFER_CUDA_ARCH_LIST", "8.9 12.0f")

    from flashinfer.compilation_context import CompilationContext
    import flashinfer.jit.mla as jit_mla

    monkeypatch.setattr(
        jit_mla,
        "current_compilation_context",
        CompilationContext(),
    )

    spec = jit_mla.gen_sparse_mla_sm120_module()
    flags = " ".join(spec.extra_cuda_cflags or [])

    assert "-gencode=arch=compute_89,code=sm_89" in flags
    assert "-gencode=arch=compute_120f,code=sm_120f" in flags


def test_sparse_mla_force_sm89_prims_gets_separate_jit_spec(monkeypatch) -> None:
    monkeypatch.setenv("FLASHINFER_CUDA_ARCH_LIST", "8.9")
    monkeypatch.setenv("FLASHINFER_SPARSE_MLA_FORCE_SM89_PRIMS", "1")

    from flashinfer.compilation_context import CompilationContext
    import flashinfer.jit.mla as jit_mla

    monkeypatch.setattr(
        jit_mla,
        "current_compilation_context",
        CompilationContext(),
    )

    spec = jit_mla.gen_sparse_mla_sm120_module()
    flags = " ".join(spec.extra_cuda_cflags or [])

    assert spec.name == "sparse_mla_sm120_sm89_prims"
    assert "-DSPARSE_MLA_FORCE_SM89_PRIMS=1" in flags


def test_sparse_mla_force_sm89_prims_default_off(monkeypatch) -> None:
    monkeypatch.setenv("FLASHINFER_CUDA_ARCH_LIST", "12.0f")
    monkeypatch.delenv("FLASHINFER_SPARSE_MLA_FORCE_SM89_PRIMS", raising=False)

    from flashinfer.compilation_context import CompilationContext
    import flashinfer.jit.mla as jit_mla

    monkeypatch.setattr(
        jit_mla,
        "current_compilation_context",
        CompilationContext(),
    )

    spec = jit_mla.gen_sparse_mla_sm120_module()
    flags = " ".join(spec.extra_cuda_cflags or [])

    assert spec.name == "sparse_mla_sm120"
    assert "SPARSE_MLA_FORCE_SM89_PRIMS" not in flags


def test_sparse_mla_runtime_gate_admits_sm89() -> None:
    from flashinfer.mla._sparse_mla_sm120 import (
        _SparseMLAPagedAttentionRunner,
        _sparse_mla_sm120_paged_attention,
        sparse_mla_sm120_decode_dsv3_2,
        sparse_mla_sm120_decode_dsv4,
    )

    gated_callables = (
        _sparse_mla_sm120_paged_attention,
        _SparseMLAPagedAttentionRunner.__init__,
        sparse_mla_sm120_decode_dsv3_2,
        sparse_mla_sm120_decode_dsv4,
    )

    for fn in gated_callables:
        assert fn.is_compute_capability_supported(89)
        assert not fn.is_compute_capability_supported(86)
