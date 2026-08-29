# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause

from __future__ import annotations

import pytest
import torch

from flashinfer.mla._sparse_mla_sm120_cache import (
    glm_nope_gather_and_dequantize,
    glm_nope_quantize_and_cache,
)
from flashinfer.utils import get_compute_capability, is_sm12x_supported


def _is_sparse_mla_test_device_supported() -> bool:
    if not torch.cuda.is_available():
        return False
    device = torch.device("cuda")
    return is_sm12x_supported(device) or get_compute_capability(device) == (8, 9)


requires_sm12x = pytest.mark.skipif(
    not _is_sparse_mla_test_device_supported(),
    reason="Sparse MLA cache helpers require SM89 or SM12x.",
)


def _pack_ref(kv: torch.Tensor) -> torch.Tensor:
    result = torch.empty(kv.shape[0], 528, dtype=torch.uint8, device=kv.device)
    for tile_idx in range(4):
        start = tile_idx * 128
        tile = kv[:, start : start + 128].float()
        scale = (tile.abs().amax(dim=-1).clamp(min=1e-4) / 448.0).to(torch.float32)
        fp8 = (tile / scale[:, None]).clamp(-448, 448).to(torch.float8_e4m3fn)
        result[:, start : start + 128] = fp8.view(torch.uint8)
        result[:, 512 + tile_idx * 4 : 512 + (tile_idx + 1) * 4] = scale.view(
            torch.uint8
        ).reshape(kv.shape[0], 4)
    return result


def _dequant_ref(packed: torch.Tensor) -> torch.Tensor:
    out = torch.empty(packed.shape[0], 512, dtype=torch.bfloat16, device=packed.device)
    for tile_idx in range(4):
        start = tile_idx * 128
        fp8 = packed[:, start : start + 128].view(torch.float8_e4m3fn).float()
        scale = packed[:, 512 + tile_idx * 4 : 512 + (tile_idx + 1) * 4]
        scale = scale.contiguous().view(torch.float32).reshape(-1, 1)
        out[:, start : start + 128] = (fp8 * scale).to(torch.bfloat16)
    return out


@requires_sm12x
def test_pack_glm_nope_cache_layout_scatter_and_negative_slot() -> None:
    torch.manual_seed(0)
    num_blocks, block_size = 3, 5
    # One extra KV row models CUDA-graph padding; only slot_mapping rows write.
    kv = torch.randn(7, 512, device="cuda", dtype=torch.bfloat16) * 3
    slot_mapping = torch.tensor([0, 7, -1, 3, 11, 14], device="cuda", dtype=torch.int64)
    kv_cache = torch.full(
        (num_blocks, block_size, 528),
        0xA5,
        device="cuda",
        dtype=torch.uint8,
    )

    glm_nope_quantize_and_cache(kv, kv_cache, slot_mapping)
    packed_ref = _pack_ref(kv)

    for token_idx, slot in enumerate(slot_mapping.cpu().tolist()):
        if slot < 0:
            continue
        block = slot // block_size
        offset = slot % block_size
        torch.testing.assert_close(kv_cache[block, offset], packed_ref[token_idx])

    untouched_slot = 2 // block_size, 2 % block_size
    assert torch.all(kv_cache[untouched_slot] == 0xA5)


@requires_sm12x
def test_pack_glm_nope_cache_skips_positive_out_of_range_slot() -> None:
    kv = torch.randn(2, 512, device="cuda", dtype=torch.bfloat16)
    slot_mapping = torch.tensor([0, 99], device="cuda", dtype=torch.int64)
    kv_cache = torch.full((1, 4, 528), 0xA5, device="cuda", dtype=torch.uint8)

    glm_nope_quantize_and_cache(kv, kv_cache, slot_mapping)
    torch.cuda.synchronize()

    torch.testing.assert_close(kv_cache[0, 0], _pack_ref(kv[:1])[0])
    assert torch.all(kv_cache[0, 1:] == 0xA5)


@requires_sm12x
def test_gather_glm_nope_cache_multiblock_roundtrip() -> None:
    torch.manual_seed(1)
    block_size = 4
    kv = torch.randn(8, 512, device="cuda", dtype=torch.bfloat16)
    kv_cache = torch.empty(4, block_size, 528, device="cuda", dtype=torch.uint8)
    slot_mapping = torch.tensor([0, 1, 2, 3, 8, 9, 10, 11], device="cuda")

    glm_nope_quantize_and_cache(kv, kv_cache, slot_mapping)

    block_table = torch.tensor([[0, 2], [2, 0]], device="cuda", dtype=torch.int32)
    workspace_starts = torch.tensor([0, 3, 5], device="cuda", dtype=torch.int32)
    seq_starts = torch.tensor([0, 3], device="cuda", dtype=torch.int64)
    out = torch.empty(5, 512, device="cuda", dtype=torch.bfloat16)

    glm_nope_gather_and_dequantize(
        kv_cache,
        out,
        block_table,
        workspace_starts,
        batch_size=2,
        seq_starts=seq_starts,
    )

    packed_rows = torch.stack(
        [
            kv_cache[0, 0],
            kv_cache[0, 1],
            kv_cache[0, 2],
            kv_cache[2, 3],
            kv_cache[0, 0],
        ]
    )
    torch.testing.assert_close(out, _dequant_ref(packed_rows))


@requires_sm12x
def test_gather_glm_nope_cache_zeroes_positive_out_of_range_physical_block() -> None:
    kv_cache = torch.empty(1, 4, 528, device="cuda", dtype=torch.uint8)
    out = torch.full((1, 512), 7, device="cuda", dtype=torch.bfloat16)
    block_table = torch.tensor([[5]], device="cuda", dtype=torch.int32)
    workspace_starts = torch.tensor([0, 1], device="cuda", dtype=torch.int32)

    glm_nope_gather_and_dequantize(
        kv_cache,
        out,
        block_table,
        workspace_starts,
        batch_size=1,
    )
    torch.cuda.synchronize()

    torch.testing.assert_close(out, torch.zeros_like(out))


@requires_sm12x
def test_pack_glm_nope_cache_accepts_4d_single_head_view() -> None:
    kv = torch.randn(1, 512, device="cuda", dtype=torch.bfloat16)
    slot_mapping = torch.tensor([3], device="cuda", dtype=torch.int64)
    kv_cache = torch.zeros(2, 1, 4, 528, device="cuda", dtype=torch.uint8)

    glm_nope_quantize_and_cache(kv, kv_cache, slot_mapping)

    torch.testing.assert_close(kv_cache[0, 0, 3], _pack_ref(kv)[0])


@pytest.mark.parametrize(
    ("workspace_starts", "message"),
    [
        ([-1, 1], "workspace_starts\\[0\\] must be non-negative"),
        ([0, 2, 1], "workspace_starts must be non-decreasing"),
        ([0, 4], "workspace_starts\\[-1\\] cannot exceed dst.shape\\[0\\]"),
    ],
)
def test_gather_glm_nope_cache_rejects_invalid_cpu_workspace_starts(
    workspace_starts: list[int],
    message: str,
) -> None:
    kv_cache = torch.empty(1, 4, 528, dtype=torch.uint8)
    dst = torch.empty(3, 512, dtype=torch.bfloat16)
    batch_size = len(workspace_starts) - 1
    block_table = torch.empty(batch_size, 1, dtype=torch.int32)

    with pytest.raises(ValueError, match=message):
        glm_nope_gather_and_dequantize(
            kv_cache,
            dst,
            block_table,
            torch.tensor(workspace_starts, dtype=torch.int32),
            batch_size=batch_size,
        )


def test_gather_glm_nope_cache_rejects_batch_size_larger_than_block_table() -> None:
    kv_cache = torch.empty(1, 4, 528, dtype=torch.uint8)
    dst = torch.empty(1, 512, dtype=torch.bfloat16)
    block_table = torch.empty(1, 1, dtype=torch.int32)
    workspace_starts = torch.tensor([0, 1, 1], dtype=torch.int32)

    with pytest.raises(ValueError, match="batch_size cannot exceed block_table"):
        glm_nope_gather_and_dequantize(
            kv_cache,
            dst,
            block_table,
            workspace_starts,
            batch_size=2,
        )
