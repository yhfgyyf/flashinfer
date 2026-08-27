"""
Public API routing tests for SM120 sparse GLM NoPE MLA.
"""

import torch

import flashinfer.mla._core as core


def _make_nope_args(backend: str = "sparse") -> dict:
    batch_size, q_len, num_heads, topk = 2, 3, 4, 5
    return {
        "query": torch.empty(
            batch_size, q_len, num_heads, 512, dtype=torch.bfloat16
        ),
        "kv_cache": torch.empty(7, 64, 528, dtype=torch.uint8),
        "workspace_buffer": torch.empty(1024, dtype=torch.uint8),
        "qk_nope_head_dim": 512,
        "kv_lora_rank": 512,
        "qk_rope_head_dim": 0,
        "block_tables": torch.zeros(
            batch_size, q_len, topk, dtype=torch.int32
        ),
        "seq_lens": torch.full((batch_size, q_len), topk, dtype=torch.int32),
        "max_seq_len": 64,
        "sparse_mla_top_k": topk,
        "bmm1_scale": 1.0,
        "bmm2_scale": 1.0,
        "backend": backend,
    }


def test_public_sparse_backend_routes_glm_nope_to_sm120_native(monkeypatch) -> None:
    calls = []

    def fake_sparse(**kwargs):
        calls.append(kwargs)
        query = kwargs["query"]
        return torch.empty(query.shape[:-1] + (512,), dtype=torch.bfloat16)

    monkeypatch.setattr(core, "is_sm12x_supported", lambda device: True)
    monkeypatch.setattr(core, "_trtllm_batch_decode_sparse_mla_sm120", fake_sparse)

    out = core.trtllm_batch_decode_with_kv_cache_mla(**_make_nope_args())

    assert out.shape == (2, 3, 4, 512)
    assert len(calls) == 1
    assert calls[0]["kv_cache"].shape == (7, 64, 528)
    assert calls[0]["kv_scale_format"] == "arbitrary_fp32_nope"
    assert calls[0]["sparse_mla_segments"][0].lengths.shape == (6,)


def test_public_auto_backend_routes_glm_nope_to_sm120_sparse(monkeypatch) -> None:
    calls = []

    def fake_sparse(**kwargs):
        calls.append(kwargs)
        query = kwargs["query"]
        return torch.empty(query.shape[:-1] + (512,), dtype=torch.bfloat16)

    monkeypatch.setattr(core, "get_compute_capability", lambda device: (12, 0))
    monkeypatch.setattr(core, "is_sm12x_supported", lambda device: True)
    monkeypatch.setattr(core, "_trtllm_batch_decode_sparse_mla_sm120", fake_sparse)

    out = core.trtllm_batch_decode_with_kv_cache_mla(**_make_nope_args("auto"))

    assert out.shape == (2, 3, 4, 512)
    assert len(calls) == 1
    assert calls[0]["kv_scale_format"] == "arbitrary_fp32_nope"


def test_public_sparse_backend_rejects_rope_layout_for_glm_nope(monkeypatch) -> None:
    monkeypatch.setattr(core, "is_sm12x_supported", lambda device: True)
    args = _make_nope_args()
    args["kv_cache"] = torch.empty(7, 64, 656, dtype=torch.uint8)

    try:
        core.trtllm_batch_decode_with_kv_cache_mla(**args)
    except ValueError as exc:
        assert "last dim 528" in str(exc)
    else:
        raise AssertionError("expected GLM NoPE public API to reject 656B KV cache")
