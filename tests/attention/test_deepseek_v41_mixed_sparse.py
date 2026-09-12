"""DeepSeek-V4.1 mixed sparse cache and attention contracts."""

from __future__ import annotations

import math

import pytest
import torch

from flashinfer.mla.deepseek_v41 import (
    DEEPSEEK_V41_GLOBAL_FORMAT,
    DEEPSEEK_V41_GLOBAL_ROW_BYTES,
    DEEPSEEK_V41_SWA_FORMAT,
    DEEPSEEK_V41_SWA_PAGE_SIZE,
    DEEPSEEK_V41_SWA_ROW_BYTES,
    _deepseek_v41_mixed_sparse_attention_with_inv_rope,
    deepseek_v41_mixed_sparse_attention,
    deepseek_v41_mixed_sparse_workspace_size,
    deepseek_v41_mixed_sparse_workspace_size_upper_bound,
    deepseek_v41_pack_global_cache,
    deepseek_v41_pack_swa_cache,
)


def _fp4_decode(data: torch.Tensor) -> torch.Tensor:
    codes = torch.stack((data & 0xF, data >> 4), dim=-1).flatten(-2)
    levels = torch.tensor(
        [0, 0.5, 1, 1.5, 2, 3, 4, 6], dtype=torch.float32, device=data.device
    )
    return levels[(codes & 7).long()] * torch.where((codes & 8) != 0, -1.0, 1.0)


def _decode_swa(rows: torch.Tensor) -> torch.Tensor:
    values = rows[:, :512].view(torch.float8_e4m3fn).float()
    scales = rows[:, 512:528].view(torch.float8_e8m0fnu).float()
    return (values.unflatten(-1, (16, 32)) * scales.unsqueeze(-1)).flatten(-2)


def _decode_global(rows: torch.Tensor) -> torch.Tensor:
    values = _fp4_decode(rows[:, :256]).unflatten(-1, (32, 16))
    scales = rows[:, 256:288].view(torch.float8_e4m3fn).float()
    return (values * scales.unsqueeze(-1)).flatten(-2)


def _make_inverse_rope_inputs(num_tokens: int, device: torch.device):
    num_positions = 3 * num_tokens + 11
    positions = (
        torch.arange(num_tokens, dtype=torch.int64, device=device) * 7 + 3
    ) % num_positions
    frequencies = torch.exp(
        -torch.arange(32, dtype=torch.float32, device=device)
        * (math.log(10_000.0) / 32)
    )
    angles = (
        torch.arange(num_positions, dtype=torch.float32, device=device)[:, None]
        * frequencies[None]
        + 0.03125
    )
    return positions.contiguous(), torch.cat((angles.cos(), angles.sin()), dim=1)


def _inverse_rope_grouped_reference(
    attention_out: torch.Tensor,
    positions: torch.Tensor,
    cos_sin: torch.Tensor,
) -> torch.Tensor:
    rotated = attention_out.float().clone()
    selected = cos_sin[positions.long()].float()
    cosine = selected[:, None, :32]
    sine = selected[:, None, 32:]
    even = attention_out[..., -64::2].float()
    odd = attention_out[..., -63::2].float()
    even_cos = even * cosine
    odd_sin = odd * sine
    odd_cos = odd * cosine
    even_sin = even * sine
    rotated[..., -64::2] = even_cos + odd_sin
    rotated[..., -63::2] = odd_cos - even_sin
    groups = attention_out.shape[1] // 8
    return (
        rotated.to(torch.bfloat16)
        .reshape(attention_out.shape[0], groups, 4096)
        .transpose(0, 1)
        .contiguous()
        .transpose(0, 1)
    )


def _gather(storage, slots, page_size, page_stride, row_stride, payload):
    if storage.ndim == 3:
        last_slot = storage.shape[0] * page_size - 1
        span = (
            (last_slot // page_size) * page_stride
            + (last_slot % page_size) * row_stride
            + payload
        )
    else:
        span = storage.numel()
    flat = storage.as_strided((span,), (1,), storage.storage_offset())
    result = torch.zeros(*slots.shape, payload, dtype=torch.uint8, device=slots.device)
    for t in range(slots.shape[0]):
        for i in range(slots.shape[1]):
            slot = int(slots[t, i])
            offset = (slot // page_size) * page_stride + (slot % page_size) * row_stride
            if slot >= 0 and offset + payload <= flat.numel():
                result[t, i].copy_(flat[offset : offset + payload])
    return result


def _attention_reference(
    q,
    swa_cache,
    swa_slots,
    sinks,
    *,
    global_cache=None,
    global_slots=None,
):
    swa_rows = _gather(
        swa_cache,
        swa_slots,
        32,
        swa_cache.stride(0),
        swa_cache.stride(1),
        DEEPSEEK_V41_SWA_ROW_BYTES,
    )
    swa_decoded = _decode_swa(swa_rows.flatten(0, 1)).unflatten(0, swa_slots.shape)
    swa_capacity = swa_cache.shape[0] * swa_cache.shape[1]

    global_decoded = None
    global_capacity = 0
    if global_cache is not None and global_slots is not None:
        global_rows = _gather(
            global_cache,
            global_slots,
            global_cache.shape[1],
            global_cache.stride(0),
            global_cache.stride(1),
            DEEPSEEK_V41_GLOBAL_ROW_BYTES,
        )
        global_decoded = _decode_global(global_rows.flatten(0, 1)).unflatten(
            0, global_slots.shape
        )
        global_capacity = global_cache.shape[0] * global_cache.shape[1]

    expected = torch.empty_like(q)
    for token in range(q.shape[0]):
        valid_swa = (swa_slots[token] >= 0) & (swa_slots[token] < swa_capacity)
        kv = swa_decoded[token, valid_swa].to(torch.bfloat16)
        if global_decoded is not None and global_slots is not None:
            valid_global = (global_slots[token] >= 0) & (
                global_slots[token] < global_capacity
            )
            kv = torch.cat((kv, global_decoded[token, valid_global].to(torch.bfloat16)))
        logits = q[token].float() @ kv.float().T * (512**-0.5)
        logits = torch.cat((logits, sinks[:, None]), dim=1)
        probabilities = logits.softmax(dim=1)[:, :-1].to(torch.bfloat16)
        expected[token] = (probabilities.float() @ kv.float()).to(torch.bfloat16)
    return expected


def test_v41_cache_format_tags_are_unambiguous():
    assert DEEPSEEK_V41_SWA_FORMAT == "fp8_e4m3_ue8m0_g32"
    assert DEEPSEEK_V41_GLOBAL_FORMAT == "fp4_e2m1_e4m3_g16"
    assert DEEPSEEK_V41_SWA_ROW_BYTES == 512 + 512 // 32
    assert DEEPSEEK_V41_GLOBAL_ROW_BYTES == 512 // 2 + 512 // 16
    assert DEEPSEEK_V41_SWA_PAGE_SIZE == 32
    assert deepseek_v41_mixed_sparse_workspace_size(1, 8, 512, 128) == (
        1 * 40 * 8 * 512 * 2 + 1 * 40 * 8 * 4
    )
    assert deepseek_v41_mixed_sparse_workspace_size(64, 8, 512, 128) == 64 * 8 * 4
    assert deepseek_v41_mixed_sparse_workspace_size(0, 8, 512, 128) == 0
    upper_bound = deepseek_v41_mixed_sparse_workspace_size_upper_bound(
        32, 8, 128, 512, 512
    )
    assert upper_bound == 155 * 8 * 512 * 2 + 155 * 8 * 4
    for num_tokens in range(1, 33):
        for swa_topk in range(128, 513, 31):
            assert (
                deepseek_v41_mixed_sparse_workspace_size(num_tokens, 8, swa_topk, 512)
                <= upper_bound
            )
    decode_upper_bound = deepseek_v41_mixed_sparse_workspace_size_upper_bound(
        1, 8, 128, 2048, 512
    )
    assert decode_upper_bound == 526336
    for swa_topk in range(128, 2049):
        assert (
            deepseek_v41_mixed_sparse_workspace_size(1, 8, swa_topk, 512)
            <= decode_upper_bound
        )


@pytest.mark.parametrize("arch", [89, 120])
@pytest.mark.parametrize("has_global", [False, True])
def test_v41_triton_offline_compile_uses_bf16_mma_and_int64_offsets(arch, has_global):
    from flashinfer.mla._deepseek_v41_sparse_triton import (
        compile_deepseek_v41_mixed_sparse_ptx,
    )

    ptx, shared_bytes = compile_deepseek_v41_mixed_sparse_ptx(
        arch,
        8,
        3,
        has_global,
        128,
    )
    assert "mma.sync" in ptx and ".bf16.bf16.f32" in ptx
    assert "mul.lo.s64" in ptx
    assert shared_bytes == (51200 if has_global else 33280)


@pytest.mark.parametrize("arch", [89, 120])
def test_v41_triton_unified_tiles_compile_without_fp4_lookup_chain(arch):
    from flashinfer.mla._deepseek_v41_sparse_triton import (
        compile_deepseek_v41_mixed_sparse_ptx,
    )

    ptx, shared_bytes = compile_deepseek_v41_mixed_sparse_ptx(
        arch,
        8,
        20,
        True,
        128,
        unified_tiles=True,
    )
    assert "mma.sync" in ptx and ".bf16.bf16.f32" in ptx
    assert "mul.lo.s64" in ptx
    assert shared_bytes == 49152


@pytest.mark.parametrize("arch", [89, 120])
def test_v41_triton_merge_offline_compile(arch):
    from flashinfer.mla._deepseek_v41_sparse_triton import (
        compile_deepseek_v41_mixed_sparse_merge_ptx,
    )

    ptx, shared_bytes = compile_deepseek_v41_mixed_sparse_merge_ptx(arch, 3)
    assert ".entry deepseek_v41_mixed_sparse_merge_kernel" in ptx
    assert "ld.global" in ptx and "st.global" in ptx
    assert shared_bytes == 0


@pytest.mark.skipif(
    torch.cuda.device_count() < 2
    or torch.cuda.get_device_capability(0) not in ((8, 9), (12, 0)),
    reason="requires two CUDA devices and a supported device 0",
)
def test_v41_rejects_cache_on_another_device():
    kv = torch.zeros(1, 512, dtype=torch.bfloat16, device="cuda:0")
    write_slots = torch.zeros(1, dtype=torch.int32, device="cuda:0")
    foreign_cache = torch.zeros(1, 32, 528, dtype=torch.uint8, device="cuda:1")

    with pytest.raises(ValueError, match="cache.*kv.device"):
        deepseek_v41_pack_swa_cache(kv, write_slots, foreign_cache)

    q = kv.view(1, 1, 512).expand(1, 8, 512).contiguous()
    read_slots = write_slots.view(1, 1)
    with pytest.raises(ValueError, match="swa_cache.*q.device"):
        deepseek_v41_mixed_sparse_attention(
            q,
            foreign_cache,
            None,
            read_slots,
            None,
            512**-0.5,
        )


@pytest.mark.skipif(
    torch.cuda.device_count() < 2
    or torch.cuda.get_device_capability(1) not in ((8, 9), (12, 0)),
    reason="requires two CUDA devices and a supported device 1",
)
def test_v41_launches_on_q_device_when_it_is_not_current():
    previous_device = torch.cuda.current_device()
    try:
        torch.cuda.set_device(0)
        q = torch.randn(1, 8, 512, dtype=torch.bfloat16, device="cuda:1")
        swa_cache = torch.zeros(1, 32, 528, dtype=torch.uint8, device="cuda:1")
        swa_slots = torch.full((1, 32), -1, dtype=torch.int32, device="cuda:1")

        result = deepseek_v41_mixed_sparse_attention(
            q,
            swa_cache,
            None,
            swa_slots,
            None,
            512**-0.5,
        )
        torch.cuda.synchronize(1)

        assert result.device == torch.device("cuda:1")
        assert torch.count_nonzero(result).item() == 0
    finally:
        torch.cuda.set_device(previous_device)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
def test_v41_zero_width_global_slots_select_swa_only_path():
    device = torch.device("cuda")
    q = torch.randn(1, 8, 512, dtype=torch.bfloat16, device=device)
    swa_cache = torch.zeros(1, 32, 528, dtype=torch.uint8, device=device)
    swa_slots = torch.full((1, 1), -1, dtype=torch.int32, device=device)
    expected = deepseek_v41_mixed_sparse_attention(
        q, swa_cache, None, swa_slots, None, 512**-0.5
    )
    actual = deepseek_v41_mixed_sparse_attention(
        q,
        swa_cache,
        torch.zeros(1, 64, 288, dtype=torch.uint8, device=device),
        swa_slots,
        torch.empty(1, 0, dtype=torch.int32, device=device),
        512**-0.5,
    )
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
@pytest.mark.parametrize(
    ("compress_ratio", "global_page_size"),
    [(1, 128), (2, 64)],
    ids=("c1", "c2"),
)
def test_v41_attention_reads_last_row_with_padded_strides(
    compress_ratio, global_page_size
):
    device = torch.device("cuda")
    prefix = 64
    swa_row_stride = 544
    swa_page_stride = 32 * swa_row_stride + 128
    swa_backing = torch.zeros(
        prefix + swa_page_stride, dtype=torch.uint8, device=device
    )
    swa_cache = swa_backing.as_strided(
        (1, 32, swa_row_stride),
        (swa_page_stride, swa_row_stride, 1),
        storage_offset=prefix,
    )
    global_row_stride = 304
    global_page_stride = global_page_size * global_row_stride + 128
    global_backing = torch.zeros(
        prefix + 2 * global_page_stride, dtype=torch.uint8, device=device
    )
    global_cache = global_backing.as_strided(
        (2, global_page_size, global_row_stride),
        (global_page_stride, global_row_stride, 1),
        storage_offset=prefix,
    )
    assert global_page_size == 128 // compress_ratio
    swa_kv = torch.linspace(-1, 1, 512, dtype=torch.bfloat16, device=device)[None]
    global_kv = torch.stack(
        (
            torch.linspace(1, -1, 512, dtype=torch.bfloat16, device=device),
            torch.linspace(-0.5, 0.75, 512, dtype=torch.bfloat16, device=device),
            torch.linspace(0.25, -1, 512, dtype=torch.bfloat16, device=device),
        )
    )
    deepseek_v41_pack_swa_cache(
        swa_kv,
        torch.tensor([31], dtype=torch.int32, device=device),
        swa_cache,
    )
    deepseek_v41_pack_global_cache(
        global_kv,
        torch.tensor(
            [global_page_size - 1, global_page_size, 2 * global_page_size - 1],
            dtype=torch.int64,
            device=device,
        ),
        global_cache,
    )
    swa_slots = torch.tensor([[31]], dtype=torch.int32, device=device)
    global_slots = torch.tensor(
        [[global_page_size - 1, global_page_size, 2 * global_page_size - 1]],
        dtype=torch.int64,
        device=device,
    )
    q = torch.ones(1, 8, 512, dtype=torch.bfloat16, device=device)
    actual = deepseek_v41_mixed_sparse_attention(
        q,
        swa_cache,
        global_cache,
        swa_slots,
        global_slots,
        512**-0.5,
    )

    swa_decoded = _decode_swa(swa_cache[0, 31, :528][None])
    global_rows = _gather(
        global_cache,
        global_slots,
        global_page_size,
        global_page_stride,
        global_row_stride,
        288,
    )[0]
    global_decoded = _decode_global(global_rows)
    kv = torch.cat((swa_decoded, global_decoded)).to(torch.bfloat16)
    logits = q[0].float() @ kv.float().T * (512**-0.5)
    probabilities = logits.softmax(dim=1).to(torch.bfloat16)
    expected = (probabilities.float() @ kv.float()).to(torch.bfloat16)
    torch.testing.assert_close(actual[0], expected, rtol=3e-2, atol=3e-2)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
@pytest.mark.parametrize("page_size", [64, 128])
def test_v41_pack_boundaries_and_page_padding(page_size):
    device = torch.device("cuda")
    values = torch.zeros(5, 512, dtype=torch.bfloat16, device=device)
    boundaries = torch.tensor(
        [0.25, 0.75, 1.25, 1.75, 2.5, 3.5, 5.0, -0.25],
        dtype=torch.bfloat16,
        device=device,
    )
    values[0, :8] = boundaries
    values[1, 480:] = torch.linspace(-448, 448, 32, device=device)
    values[2].fill_(2**-20)
    values[3, :2] = torch.tensor(
        [-0.29296875, 1.40625], dtype=torch.bfloat16, device=device
    )
    values[4, :2] = torch.tensor(
        [-0.5859375, 2.8125], dtype=torch.bfloat16, device=device
    )

    swa_backing = torch.full(
        (2 * (32 * 544 + 64),), 0xA5, dtype=torch.uint8, device=device
    )
    swa = swa_backing.as_strided((2, 32, 544), (32 * 544 + 64, 544, 1))
    swa_slots = torch.tensor([0, 31, 32, 33, 63], dtype=torch.int32, device=device)
    deepseek_v41_pack_swa_cache(values, swa_slots, swa)
    swa_rows = _gather(swa, swa_slots[None], 32, swa.stride(0), 544, 528)[0]
    swa_dequant = _decode_swa(swa_rows)
    assert torch.isfinite(swa_dequant).all()
    swa_amax = values.float().unflatten(-1, (16, 32)).abs().amax(dim=-1)
    expected_swa_scales = torch.pow(
        2.0,
        torch.ceil(torch.log2(torch.clamp_min(swa_amax, 1.0e-4) / 448.0)),
    ).to(torch.float8_e8m0fnu)
    assert torch.equal(swa_rows[:, 512:528], expected_swa_scales.view(torch.uint8))

    global_backing = torch.full(
        (2 * (page_size * 304 + 128),), 0xA5, dtype=torch.uint8, device=device
    )
    global_cache = global_backing.as_strided(
        (2, page_size, 304), (page_size * 304 + 128, 304, 1)
    )
    global_slots = torch.tensor(
        [0, page_size - 1, page_size, 1, 2], dtype=torch.int64, device=device
    )
    deepseek_v41_pack_global_cache(values, global_slots, global_cache)
    global_rows = _gather(
        global_cache,
        global_slots[None],
        page_size,
        global_cache.stride(0),
        304,
        288,
    )[0]
    global_dequant = _decode_global(global_rows)
    assert torch.isfinite(global_dequant).all()
    global_amax = values.float().unflatten(-1, (32, 16)).abs().amax(dim=-1)
    expected_global_scales = (torch.clamp_min(global_amax, 6 * 2**-9) / 6).to(
        torch.float8_e4m3fn
    )
    assert torch.equal(
        global_rows[:, 256:288], expected_global_scales.view(torch.uint8)
    )
    assert global_rows[3, 0].item() == 0x7A
    assert global_rows[4, 0].item() == 0x7A
    assert torch.all(swa_backing[32 * 544 : 32 * 544 + 64] == 0xA5)
    assert torch.all(global_backing[page_size * 304 : page_size * 304 + 128] == 0xA5)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
@pytest.mark.parametrize("num_heads", [8, 16, 32])
@pytest.mark.parametrize("with_global", [False, True])
@pytest.mark.parametrize("num_tokens", [1, 33])
def test_v41_attention_matches_selected_row_reference(
    num_heads, with_global, num_tokens
):
    torch.manual_seed(7)
    device = torch.device("cuda")
    q = torch.randn(num_tokens, num_heads, 512, dtype=torch.bfloat16, device=device)
    # Make the post-RoPE tail observable rather than statistically incidental.
    q[..., -32:] = torch.arange(32, device=device) / 32
    swa_kv = torch.randn(40, 512, dtype=torch.bfloat16, device=device)
    swa_cache = torch.zeros(2, 32, 528, dtype=torch.uint8, device=device)
    swa_write_slots = torch.arange(40, dtype=torch.int32, device=device)
    deepseek_v41_pack_swa_cache(swa_kv, swa_write_slots, swa_cache)
    swa_slot_pattern = torch.tensor(
        [[0, 31, 32, -1, 999], [1, 2, 3, 4, -1], [39, 0, -1, -1, -1]],
        dtype=torch.int32,
        device=device,
    )
    swa_slot_prefix = swa_slot_pattern.repeat((num_tokens + 2) // 3, 1)[:num_tokens]
    swa_slots = torch.cat(
        (
            swa_slot_prefix,
            torch.full((num_tokens, 125), -1, dtype=torch.int32, device=device),
        ),
        dim=1,
    )

    global_cache = None
    global_slots = None
    if with_global:
        global_kv = torch.randn(70, 512, dtype=torch.bfloat16, device=device)
        global_cache = torch.zeros(2, 64, 288, dtype=torch.uint8, device=device)
        deepseek_v41_pack_global_cache(
            global_kv,
            torch.arange(70, dtype=torch.int64, device=device),
            global_cache,
        )
        global_slot_pattern = torch.tensor(
            [[0, 63, 64, -1], [2, 4, 69, 500], [3, -1, -1, -1]],
            dtype=torch.int64,
            device=device,
        )
        global_slot_prefix = global_slot_pattern.repeat((num_tokens + 2) // 3, 1)[
            :num_tokens
        ]
        global_slots = torch.cat(
            (
                global_slot_prefix,
                torch.full((num_tokens, 66), -1, dtype=torch.int64, device=device),
            ),
            dim=1,
        )

    sinks = torch.linspace(-1, 1, num_heads, dtype=torch.float32, device=device)
    scale = 1 / math.sqrt(512)
    workspace = torch.empty(
        deepseek_v41_mixed_sparse_workspace_size(
            num_tokens,
            num_heads,
            swa_slots.shape[1],
            0 if global_slots is None else global_slots.shape[1],
        ),
        dtype=torch.uint8,
        device=device,
    )
    actual = deepseek_v41_mixed_sparse_attention(
        q,
        swa_cache,
        global_cache,
        swa_slots,
        global_slots,
        scale,
        sinks,
        workspace=workspace,
    )

    swa_rows = _gather(swa_cache, swa_slots, 32, swa_cache.stride(0), 528, 528)
    swa_decoded = _decode_swa(swa_rows.flatten(0, 1)).unflatten(0, swa_slots.shape)
    if with_global:
        assert global_cache is not None and global_slots is not None
        global_rows = _gather(
            global_cache, global_slots, 64, global_cache.stride(0), 288, 288
        )
        global_decoded = _decode_global(global_rows.flatten(0, 1)).unflatten(
            0, global_slots.shape
        )

    expected = torch.empty_like(actual)
    for token in range(num_tokens):
        valid_swa = (swa_slots[token] >= 0) & (swa_slots[token] < 64)
        kv = swa_decoded[token, valid_swa].to(torch.bfloat16)
        if with_global:
            assert global_slots is not None
            valid_global = (global_slots[token] >= 0) & (global_slots[token] < 128)
            kv = torch.cat((kv, global_decoded[token, valid_global].to(torch.bfloat16)))
        logits = q[token].float() @ kv.float().T * scale
        logits = torch.cat((logits, sinks[:, None]), dim=1)
        probs = logits.softmax(dim=1)[:, :-1].to(torch.bfloat16)
        expected[token] = (probs.float() @ kv.float()).to(torch.bfloat16)
    torch.testing.assert_close(actual, expected, rtol=3e-2, atol=3e-2)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
@pytest.mark.parametrize(
    ("num_heads", "swa_topk", "global_topk", "global_page_size"),
    [
        (8, 128, 0, None),
        (16, 128, 0, None),
        (32, 128, 0, None),
        (8, 128, 31, 128),
        (16, 128, 32, 64),
        (32, 128, 33, 128),
        (8, 128, 63, 64),
        (16, 128, 64, 128),
        (32, 128, 65, 64),
        (8, 31, 31, 128),
        (16, 32, 32, 64),
        (32, 33, 33, 128),
        (8, 63, 63, 64),
        (16, 64, 64, 128),
        (32, 65, 65, 64),
    ],
    ids=(
        "c0-h8-swa128",
        "c0-h16-swa128",
        "c0-h32-swa128",
        "mixed-h8-global-before32",
        "mixed-h16-global-at32",
        "mixed-h32-global-after32",
        "mixed-h8-global-before64",
        "mixed-h16-global-at64",
        "mixed-h32-global-after64",
        "c1-before32",
        "c2-at32",
        "c1-after32",
        "c2-before64",
        "c1-at64",
        "c2-after64",
    ),
)
def test_v41_prefill_candidate_boundaries_match_reference(
    num_heads, swa_topk, global_topk, global_page_size
):
    torch.manual_seed(29)
    device = torch.device("cuda")
    num_tokens = 33
    swa_capacity = 128
    q = torch.randn(num_tokens, num_heads, 512, dtype=torch.bfloat16, device=device)
    q[..., -32:] = torch.arange(32, device=device) / 16
    swa_kv = torch.randn(swa_capacity, 512, dtype=torch.bfloat16, device=device)
    swa_row_stride = 541
    swa_page_stride = 32 * swa_row_stride + 7
    swa_backing = torch.empty(3 + 4 * swa_page_stride, dtype=torch.uint8, device=device)
    swa_cache = swa_backing.as_strided(
        (4, 32, 528),
        (swa_page_stride, swa_row_stride, 1),
        storage_offset=3,
    )
    deepseek_v41_pack_swa_cache(
        swa_kv,
        torch.arange(swa_capacity, dtype=torch.int32, device=device),
        swa_cache,
    )
    swa_slots = torch.stack(
        [
            torch.arange(swa_topk, dtype=torch.int32, device=device).roll(token)
            for token in range(num_tokens)
        ]
    )
    swa_slots[:, 7::17] = -1
    swa_slots[0, 0] = swa_capacity
    swa_slots[-1].fill_(-1)

    global_cache = None
    global_slots = None
    if global_page_size is not None:
        global_capacity = 2 * global_page_size
        global_kv = torch.randn(
            global_capacity, 512, dtype=torch.bfloat16, device=device
        )
        global_row_stride = 301
        global_page_stride = global_page_size * global_row_stride + 7
        global_backing = torch.empty(
            3 + 2 * global_page_stride, dtype=torch.uint8, device=device
        )
        global_cache = global_backing.as_strided(
            (2, global_page_size, 288),
            (global_page_stride, global_row_stride, 1),
            storage_offset=3,
        )
        deepseek_v41_pack_global_cache(
            global_kv,
            torch.arange(global_capacity, dtype=torch.int64, device=device),
            global_cache,
        )
        global_slots = torch.stack(
            [
                torch.arange(global_topk, dtype=torch.int64, device=device).roll(
                    3 * token
                )
                for token in range(num_tokens)
            ]
        )
        global_slots[:, 5::13] = -1
        global_slots[0, 0] = global_capacity
        global_slots[-1].fill_(-1)

    sinks = torch.linspace(-2, 2, num_heads, dtype=torch.float32, device=device)
    workspace = torch.empty(
        deepseek_v41_mixed_sparse_workspace_size(
            num_tokens, num_heads, swa_topk, global_topk
        ),
        dtype=torch.uint8,
        device=device,
    )
    actual = deepseek_v41_mixed_sparse_attention(
        q,
        swa_cache,
        global_cache,
        swa_slots,
        global_slots,
        512**-0.5,
        sinks,
        workspace=workspace,
    )
    expected = _attention_reference(
        q,
        swa_cache,
        swa_slots,
        sinks,
        global_cache=global_cache,
        global_slots=global_slots,
    )

    torch.testing.assert_close(actual, expected, rtol=3e-2, atol=3e-2)
    assert torch.count_nonzero(actual[-1]).item() == 0


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
@pytest.mark.parametrize("num_heads", [8, 16, 32])
@pytest.mark.parametrize("num_tokens", [1, 16, 32, 33, 96, 192])
def test_v41_dense_candidates_cover_decode_splits_and_prefill(num_heads, num_tokens):
    torch.manual_seed(17)
    device = torch.device("cuda")
    swa_rows, global_rows = 128, 512
    swa_page_stride, swa_row_stride = 32 * 544 + 64, 544
    global_page_stride, global_row_stride = 128 * 304 + 128, 304
    swa_backing = torch.full(
        (4 * swa_page_stride,), 0xA5, dtype=torch.uint8, device=device
    )
    swa_cache = swa_backing.as_strided(
        (4, 32, 544), (swa_page_stride, swa_row_stride, 1)
    )
    global_backing = torch.full(
        (4 * global_page_stride,), 0xA5, dtype=torch.uint8, device=device
    )
    global_cache = global_backing.as_strided(
        (4, 128, 304), (global_page_stride, global_row_stride, 1)
    )
    swa_kv = torch.randn(swa_rows, 512, dtype=torch.bfloat16, device=device)
    global_kv = torch.randn(global_rows, 512, dtype=torch.bfloat16, device=device)
    deepseek_v41_pack_swa_cache(
        swa_kv,
        torch.arange(swa_rows, dtype=torch.int32, device=device),
        swa_cache,
    )
    deepseek_v41_pack_global_cache(
        global_kv,
        torch.arange(global_rows, dtype=torch.int64, device=device),
        global_cache,
    )
    swa_slots = torch.stack(
        [
            torch.arange(swa_rows, dtype=torch.int32, device=device).roll(t)
            for t in range(num_tokens)
        ]
    )
    global_slots = torch.stack(
        [
            torch.arange(global_rows, dtype=torch.int64, device=device).roll(3 * t)
            for t in range(num_tokens)
        ]
    )
    q = torch.randn(num_tokens, num_heads, 512, dtype=torch.bfloat16, device=device)
    q[..., -32:] = torch.arange(32, device=device) / 32
    sinks = torch.linspace(-1, 1, num_heads, dtype=torch.float32, device=device)
    workspace = torch.empty(
        deepseek_v41_mixed_sparse_workspace_size(
            num_tokens, num_heads, swa_rows, global_rows
        ),
        dtype=torch.uint8,
        device=device,
    )
    actual = deepseek_v41_mixed_sparse_attention(
        q,
        swa_cache,
        global_cache,
        swa_slots,
        global_slots,
        512**-0.5,
        sinks,
        workspace=workspace,
    )

    swa_pool = _decode_swa(
        _gather(
            swa_cache,
            torch.arange(swa_rows, device=device)[None],
            32,
            swa_page_stride,
            swa_row_stride,
            528,
        )[0]
    )
    global_pool = _decode_global(
        _gather(
            global_cache,
            torch.arange(global_rows, device=device)[None],
            128,
            global_page_stride,
            global_row_stride,
            288,
        )[0]
    )
    kv = torch.cat(
        (swa_pool[swa_slots.long()], global_pool[global_slots.long()]), dim=1
    ).to(torch.bfloat16)
    logits = torch.einsum("thd,tkd->thk", q.float(), kv.float()) * (512**-0.5)
    logits = torch.cat((logits, sinks[None, :, None].expand(num_tokens, -1, -1)), dim=2)
    probs = logits.softmax(dim=2)[..., :-1].to(torch.bfloat16)
    expected = torch.einsum("thk,tkd->thd", probs.float(), kv.float()).to(
        torch.bfloat16
    )
    torch.testing.assert_close(actual, expected, rtol=3e-2, atol=3e-2)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
@pytest.mark.parametrize("num_tokens", [63, 64, 65, 127, 128, 129])
def test_v41_prefill_token_boundaries(num_tokens):
    test_v41_dense_candidates_cover_decode_splits_and_prefill(8, num_tokens)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
def test_v41_cuda_graph_changed_inputs_and_sinks_preserve_pointers():
    torch.manual_seed(31)
    device = torch.device("cuda")
    num_tokens, num_heads, topk = 1, 8, 32
    swa_capacity = 64
    global_capacity = 64
    q = torch.randn(num_tokens, num_heads, 512, dtype=torch.bfloat16, device=device)
    swa_kv = torch.randn(swa_capacity, 512, dtype=torch.bfloat16, device=device)
    global_kv = torch.randn(global_capacity, 512, dtype=torch.bfloat16, device=device)
    swa_cache = torch.empty(2, 32, 528, dtype=torch.uint8, device=device)
    global_cache = torch.empty(1, 64, 288, dtype=torch.uint8, device=device)
    swa_write_slots = torch.arange(swa_capacity, dtype=torch.int32, device=device)
    global_write_slots = torch.arange(global_capacity, dtype=torch.int64, device=device)
    deepseek_v41_pack_swa_cache(swa_kv, swa_write_slots, swa_cache)
    deepseek_v41_pack_global_cache(global_kv, global_write_slots, global_cache)
    swa_slots = torch.arange(topk, dtype=torch.int32, device=device)[None]
    global_slots = torch.arange(topk, dtype=torch.int64, device=device)[None]
    sinks = torch.linspace(-1, 1, num_heads, dtype=torch.float32, device=device)
    out_backing = torch.full(
        (num_tokens + 2, num_heads, 512),
        123,
        dtype=torch.bfloat16,
        device=device,
    )
    out = out_backing[1:-1]
    assert out.is_contiguous()
    workspace = torch.empty(
        deepseek_v41_mixed_sparse_workspace_size(num_tokens, num_heads, topk, topk),
        dtype=torch.uint8,
        device=device,
    )

    def run():
        return deepseek_v41_mixed_sparse_attention(
            q,
            swa_cache,
            global_cache,
            swa_slots,
            global_slots,
            512**-0.5,
            sinks,
            out=out,
            workspace=workspace,
        )

    assert run().data_ptr() == out.data_ptr()
    torch.cuda.synchronize()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        run()

    tensors = (
        q,
        swa_cache,
        global_cache,
        swa_slots,
        global_slots,
        sinks,
        out,
        workspace,
    )
    pointers = tuple(tensor.data_ptr() for tensor in tensors)
    for replay in range(3):
        q.copy_(torch.randn_like(q))
        swa_kv.copy_(torch.randn_like(swa_kv))
        global_kv.copy_(torch.randn_like(global_kv))
        deepseek_v41_pack_swa_cache(swa_kv, swa_write_slots, swa_cache)
        deepseek_v41_pack_global_cache(global_kv, global_write_slots, global_cache)
        swa_pattern = torch.arange(topk, dtype=torch.int32, device=device).roll(
            replay + 1
        )
        global_pattern = torch.arange(topk, dtype=torch.int64, device=device).roll(
            3 * replay + 1
        )
        swa_pattern[0] = -1
        swa_pattern[1] = swa_capacity
        global_pattern[0] = -1
        global_pattern[1] = global_capacity
        swa_slots.copy_(swa_pattern[None])
        global_slots.copy_(global_pattern[None])
        sinks.copy_(
            torch.linspace(
                -2 + replay,
                2 + replay,
                num_heads,
                dtype=torch.float32,
                device=device,
            )
        )
        out.fill_(float("nan"))

        graph.replay()
        torch.cuda.synchronize()

        expected = _attention_reference(
            q,
            swa_cache,
            swa_slots,
            sinks,
            global_cache=global_cache,
            global_slots=global_slots,
        )
        torch.testing.assert_close(out, expected, rtol=3e-2, atol=3e-2)
        assert tuple(tensor.data_ptr() for tensor in tensors) == pointers
        assert torch.all(out_backing[0] == 123)
        assert torch.all(out_backing[-1] == 123)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
def test_v41_c0_cuda_graph_replay_valid_all_invalid_valid():
    torch.manual_seed(37)
    device = torch.device("cuda")
    num_tokens, num_heads, topk = 33, 8, 128
    q = torch.randn(num_tokens, num_heads, 512, dtype=torch.bfloat16, device=device)
    swa_kv = torch.randn(topk, 512, dtype=torch.bfloat16, device=device)
    swa_cache = torch.empty(4, 32, 528, dtype=torch.uint8, device=device)
    write_slots = torch.arange(topk, dtype=torch.int32, device=device)
    deepseek_v41_pack_swa_cache(swa_kv, write_slots, swa_cache)
    swa_slots = write_slots.repeat(num_tokens, 1)
    sinks = torch.linspace(-1, 1, num_heads, dtype=torch.float32, device=device)
    out = torch.empty_like(q)
    workspace = torch.empty(
        deepseek_v41_mixed_sparse_workspace_size(num_tokens, num_heads, topk),
        dtype=torch.uint8,
        device=device,
    )

    def run():
        return deepseek_v41_mixed_sparse_attention(
            q,
            swa_cache,
            None,
            swa_slots,
            None,
            512**-0.5,
            sinks,
            out=out,
            workspace=workspace,
        )

    assert run().data_ptr() == out.data_ptr()
    torch.cuda.synchronize()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        run()

    tensors = (q, swa_cache, swa_slots, sinks, out, workspace)
    pointers = tuple(tensor.data_ptr() for tensor in tensors)
    for replay in range(3):
        q.copy_(torch.randn_like(q))
        swa_kv.copy_(torch.randn_like(swa_kv))
        deepseek_v41_pack_swa_cache(swa_kv, write_slots, swa_cache)
        if replay == 1:
            swa_slots.fill_(-1)
        else:
            pattern = write_slots.roll(replay + 1)
            swa_slots.copy_(pattern.repeat(num_tokens, 1))
            swa_slots[:, replay::17] = -1
        sinks.copy_(
            torch.linspace(
                -2 + replay,
                2 + replay,
                num_heads,
                dtype=torch.float32,
                device=device,
            )
        )
        out.fill_(float("nan"))

        graph.replay()
        torch.cuda.synchronize()

        expected = _attention_reference(q, swa_cache, swa_slots, sinks)
        torch.testing.assert_close(out, expected, rtol=3e-2, atol=3e-2)
        assert torch.isfinite(out).all()
        if replay == 1:
            assert torch.count_nonzero(out).item() == 0
        assert tuple(tensor.data_ptr() for tensor in tensors) == pointers


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
def test_v41_full_multisplit_cuda_graph_overwrites_padded_rows():
    device = torch.device("cuda")
    num_tokens, num_heads = 3, 8
    swa_rows, global_rows = 128, 512
    swa_page_stride, swa_row_stride = 32 * 544 + 64, 544
    global_page_stride, global_row_stride = 128 * 304 + 128, 304
    prefix, suffix = 64, 96

    swa_backing = torch.full(
        (prefix + 4 * swa_page_stride + suffix,),
        0xA5,
        dtype=torch.uint8,
        device=device,
    )
    swa_cache = swa_backing.as_strided(
        (4, 32, 544),
        (swa_page_stride, swa_row_stride, 1),
        storage_offset=prefix,
    )
    global_backing = torch.full(
        (prefix + 4 * global_page_stride + suffix,),
        0xA5,
        dtype=torch.uint8,
        device=device,
    )
    global_cache = global_backing.as_strided(
        (4, 128, 304),
        (global_page_stride, global_row_stride, 1),
        storage_offset=prefix,
    )
    swa_kv = torch.randn(swa_rows, 512, dtype=torch.bfloat16, device=device)
    global_kv = torch.randn(global_rows, 512, dtype=torch.bfloat16, device=device)
    deepseek_v41_pack_swa_cache(
        swa_kv,
        torch.arange(swa_rows, dtype=torch.int32, device=device),
        swa_cache,
    )
    deepseek_v41_pack_global_cache(
        global_kv,
        torch.arange(global_rows, dtype=torch.int32, device=device),
        global_cache,
    )
    swa_snapshot = swa_backing.clone()
    global_snapshot = global_backing.clone()
    deepseek_v41_pack_swa_cache(
        swa_kv[:1],
        torch.tensor([swa_rows], dtype=torch.int32, device=device),
        swa_cache,
    )
    deepseek_v41_pack_global_cache(
        global_kv[:1],
        torch.tensor([global_rows], dtype=torch.int64, device=device),
        global_cache,
    )
    assert torch.equal(swa_backing, swa_snapshot)
    assert torch.equal(global_backing, global_snapshot)
    assert torch.all(swa_backing[:prefix] == 0xA5)
    assert torch.all(global_backing[:prefix] == 0xA5)

    swa_slots = torch.stack(
        (
            torch.arange(swa_rows, dtype=torch.int32, device=device),
            torch.full((swa_rows,), -1, dtype=torch.int32, device=device),
            torch.full((swa_rows,), swa_rows, dtype=torch.int32, device=device),
        )
    )
    global_slots = torch.stack(
        (
            torch.arange(global_rows, dtype=torch.int64, device=device),
            torch.full((global_rows,), -1, dtype=torch.int64, device=device),
            torch.full((global_rows,), global_rows, dtype=torch.int64, device=device),
        )
    )
    q = torch.randn(num_tokens, num_heads, 512, dtype=torch.bfloat16, device=device)
    sinks = torch.linspace(-1, 1, num_heads, dtype=torch.float32, device=device)
    out = torch.empty_like(q)
    workspace = torch.empty(
        deepseek_v41_mixed_sparse_workspace_size(
            num_tokens, num_heads, swa_rows, global_rows
        ),
        dtype=torch.uint8,
        device=device,
    )

    def run():
        deepseek_v41_mixed_sparse_attention(
            q,
            swa_cache,
            global_cache,
            swa_slots,
            global_slots,
            512**-0.5,
            sinks,
            out=out,
            workspace=workspace,
        )

    run()
    torch.cuda.synchronize()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        run()
    for replay in range(100):
        swa_kv.copy_(torch.randn_like(swa_kv))
        global_kv.copy_(torch.randn_like(global_kv))
        deepseek_v41_pack_swa_cache(
            swa_kv,
            torch.arange(swa_rows, dtype=torch.int32, device=device),
            swa_cache,
        )
        deepseek_v41_pack_global_cache(
            global_kv,
            torch.arange(global_rows, dtype=torch.int64, device=device),
            global_cache,
        )
        swa_slots[0].copy_(
            torch.arange(swa_rows, dtype=torch.int32, device=device).roll(replay + 1)
        )
        global_slots[0].copy_(
            torch.arange(global_rows, dtype=torch.int64, device=device).roll(
                3 * replay + 1
            )
        )
        q.copy_(torch.randn_like(q))
        out.fill_(float("nan"))
        graph.replay()
        torch.cuda.synchronize()

        swa_decoded = _decode_swa(
            _gather(
                swa_cache,
                swa_slots[:1],
                32,
                swa_page_stride,
                544,
                528,
            ).flatten(0, 1)
        )
        global_decoded = _decode_global(
            _gather(
                global_cache,
                global_slots[:1],
                128,
                global_page_stride,
                304,
                288,
            ).flatten(0, 1)
        )
        kv = torch.cat((swa_decoded, global_decoded)).to(torch.bfloat16)
        logits = q[0].float() @ kv.float().T * (512**-0.5)
        logits = torch.cat((logits, sinks[:, None]), dim=1)
        probs = logits.softmax(dim=1)[:, :-1].to(torch.bfloat16)
        expected = (probs.float() @ kv.float()).to(torch.bfloat16)
        torch.testing.assert_close(out[0], expected, rtol=3e-2, atol=3e-2)
        assert torch.isfinite(out[1:]).all()
        assert torch.count_nonzero(out[1:]).item() == 0
        assert torch.all(swa_backing[:prefix] == 0xA5)
        assert torch.all(global_backing[:prefix] == 0xA5)
        assert torch.all(swa_cache[..., 528:] == 0xA5)
    assert torch.all(global_cache[..., 288:] == 0xA5)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
@pytest.mark.parametrize("swa_topk", [32, 96])
def test_v41_swa_only_all_invalid_returns_zero(swa_topk):
    device = torch.device("cuda")
    q = torch.randn(1, 8, 512, dtype=torch.bfloat16, device=device)
    swa_cache = torch.zeros(1, 32, 528, dtype=torch.uint8, device=device)
    swa_slots = torch.full((1, swa_topk), -1, dtype=torch.int32, device=device)
    out = torch.full_like(q, float("nan"))
    workspace = torch.empty(
        deepseek_v41_mixed_sparse_workspace_size(1, 8, swa_topk),
        dtype=torch.uint8,
        device=device,
    )

    result = deepseek_v41_mixed_sparse_attention(
        q,
        swa_cache,
        None,
        swa_slots,
        None,
        512**-0.5,
        out=out,
        workspace=workspace,
    )

    assert result.data_ptr() == out.data_ptr()
    assert torch.isfinite(result).all()
    assert torch.count_nonzero(result).item() == 0


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
@pytest.mark.parametrize(
    ("num_tokens", "num_heads", "global_page_size", "global_topk"),
    [(1, 8, None, 0), (16, 16, 64, 33), (33, 32, 128, 65)],
    ids=("c0-split", "c2-merge", "c1-prefill"),
)
def test_v41_fused_inverse_rope_matches_unfused_bf16_boundary(
    num_tokens, num_heads, global_page_size, global_topk
):
    torch.manual_seed(41 + num_tokens)
    device = torch.device("cuda")
    swa_topk = 128
    q = torch.randn(num_tokens, num_heads, 512, dtype=torch.bfloat16, device=device)
    swa_kv = torch.randn(swa_topk, 512, dtype=torch.bfloat16, device=device)
    swa_cache = torch.empty(4, 32, 528, dtype=torch.uint8, device=device)
    deepseek_v41_pack_swa_cache(
        swa_kv,
        torch.arange(swa_topk, dtype=torch.int32, device=device),
        swa_cache,
    )
    swa_slots = torch.stack(
        [
            torch.arange(swa_topk, dtype=torch.int32, device=device).roll(token)
            for token in range(num_tokens)
        ]
    )
    swa_slots[:, 7::19] = -1

    global_cache = None
    global_slots = None
    if global_page_size is not None:
        global_capacity = 2 * global_page_size
        global_kv = torch.randn(
            global_capacity, 512, dtype=torch.bfloat16, device=device
        )
        global_cache = torch.empty(
            2, global_page_size, 288, dtype=torch.uint8, device=device
        )
        deepseek_v41_pack_global_cache(
            global_kv,
            torch.arange(global_capacity, dtype=torch.int64, device=device),
            global_cache,
        )
        global_slots = torch.stack(
            [
                torch.arange(global_topk, dtype=torch.int64, device=device).roll(
                    3 * token
                )
                for token in range(num_tokens)
            ]
        )
        global_slots[:, 5::17] = -1

    sinks = torch.linspace(-1, 1, num_heads, dtype=torch.float32, device=device)
    workspace_bytes = deepseek_v41_mixed_sparse_workspace_size(
        num_tokens, num_heads, swa_topk, global_topk
    )
    ordinary = deepseek_v41_mixed_sparse_attention(
        q,
        swa_cache,
        global_cache,
        swa_slots,
        global_slots,
        512**-0.5,
        sinks,
        workspace=torch.empty(workspace_bytes, dtype=torch.uint8, device=device),
    )
    positions, cos_sin = _make_inverse_rope_inputs(num_tokens, device)
    groups = num_heads // 8
    token_offset = 2
    total_tokens = num_tokens + 5
    sentinel = 123.0
    grouped_out = torch.full(
        (groups, total_tokens, 4096),
        sentinel,
        dtype=torch.bfloat16,
        device=device,
    )

    actual = _deepseek_v41_mixed_sparse_attention_with_inv_rope(
        q,
        swa_cache,
        global_cache,
        swa_slots,
        global_slots,
        512**-0.5,
        sinks,
        positions=positions,
        cos_sin=cos_sin,
        grouped_out=grouped_out,
        token_offset=token_offset,
        workspace=torch.empty(workspace_bytes, dtype=torch.uint8, device=device),
    )

    expected = _inverse_rope_grouped_reference(ordinary, positions, cos_sin)
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)
    assert actual.shape == (num_tokens, groups, 4096)
    assert actual.stride() == (4096, total_tokens * 4096, 1)
    assert actual.data_ptr() == grouped_out[:, token_offset:].data_ptr()
    assert torch.all(grouped_out[:, :token_offset] == sentinel)
    assert torch.all(grouped_out[:, token_offset + num_tokens :] == sentinel)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
def test_v41_fused_inverse_rope_generic_main_graph_reads_changed_positions():
    torch.manual_seed(67)
    device = torch.device("cuda")
    num_tokens, num_heads, swa_topk = 33, 16, 256
    q = torch.randn(num_tokens, num_heads, 512, dtype=torch.bfloat16, device=device)
    swa_kv = torch.randn(swa_topk, 512, dtype=torch.bfloat16, device=device)
    swa_cache = torch.empty(8, 32, 528, dtype=torch.uint8, device=device)
    write_slots = torch.arange(swa_topk, dtype=torch.int32, device=device)
    deepseek_v41_pack_swa_cache(swa_kv, write_slots, swa_cache)
    swa_slots = torch.stack(
        [write_slots.roll(3 * token) for token in range(num_tokens)]
    )
    swa_slots[:, 11::23] = -1
    sinks = torch.linspace(-1, 1, num_heads, dtype=torch.float32, device=device)
    workspace_bytes = deepseek_v41_mixed_sparse_workspace_size(
        num_tokens, num_heads, swa_topk
    )
    ordinary = deepseek_v41_mixed_sparse_attention(
        q,
        swa_cache,
        None,
        swa_slots,
        None,
        512**-0.5,
        sinks,
        workspace=torch.empty(workspace_bytes, dtype=torch.uint8, device=device),
    )
    positions, cos_sin = _make_inverse_rope_inputs(num_tokens, device)
    token_offset = 2
    total_tokens = num_tokens + 4
    sentinel = 91.0
    grouped_out = torch.full(
        (num_heads // 8, total_tokens, 4096),
        sentinel,
        dtype=torch.bfloat16,
        device=device,
    )
    workspace = torch.empty(workspace_bytes, dtype=torch.uint8, device=device)

    def run():
        return _deepseek_v41_mixed_sparse_attention_with_inv_rope(
            q,
            swa_cache,
            None,
            swa_slots,
            None,
            512**-0.5,
            sinks,
            positions=positions,
            cos_sin=cos_sin,
            grouped_out=grouped_out,
            token_offset=token_offset,
            workspace=workspace,
        )

    run()
    torch.cuda.synchronize()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        run()

    tensors = (
        q,
        swa_cache,
        swa_slots,
        sinks,
        positions,
        cos_sin,
        grouped_out,
        workspace,
    )
    pointers = tuple(tensor.data_ptr() for tensor in tensors)
    previous = None
    for replay in range(3):
        positions.copy_(
            (torch.arange(num_tokens, device=device) * (replay + 2) + replay + 1)
            % cos_sin.shape[0]
        )
        grouped_out.fill_(sentinel)

        graph.replay()
        torch.cuda.synchronize()

        actual = grouped_out[:, token_offset : token_offset + num_tokens].transpose(
            0, 1
        )
        expected = _inverse_rope_grouped_reference(ordinary, positions, cos_sin)
        torch.testing.assert_close(actual, expected, rtol=0, atol=0)
        assert torch.all(grouped_out[:, :token_offset] == sentinel)
        assert torch.all(grouped_out[:, token_offset + num_tokens :] == sentinel)
        assert tuple(tensor.data_ptr() for tensor in tensors) == pointers
        if previous is not None:
            assert not torch.equal(actual, previous)
        previous = actual.clone()


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
def test_v41_fused_inverse_rope_graph_composes_decode_and_prefill_slices():
    torch.manual_seed(73)
    device = torch.device("cuda")
    num_heads, swa_topk = 16, 128
    decode_tokens, prefill_tokens = 16, 33
    q_decode = torch.randn(
        decode_tokens, num_heads, 512, dtype=torch.bfloat16, device=device
    )
    q_prefill = torch.randn(
        prefill_tokens, num_heads, 512, dtype=torch.bfloat16, device=device
    )
    swa_kv = torch.randn(swa_topk, 512, dtype=torch.bfloat16, device=device)
    swa_cache = torch.empty(4, 32, 528, dtype=torch.uint8, device=device)
    write_slots = torch.arange(swa_topk, dtype=torch.int32, device=device)
    deepseek_v41_pack_swa_cache(swa_kv, write_slots, swa_cache)
    decode_slots = write_slots.repeat(decode_tokens, 1)
    prefill_slots = write_slots.repeat(prefill_tokens, 1)
    sinks = torch.linspace(-1, 1, num_heads, dtype=torch.float32, device=device)
    decode_positions, decode_cos_sin = _make_inverse_rope_inputs(decode_tokens, device)
    prefill_positions, prefill_cos_sin = _make_inverse_rope_inputs(
        prefill_tokens, device
    )
    cos_sin = torch.cat((decode_cos_sin, prefill_cos_sin), dim=0).contiguous()
    prefill_positions.add_(decode_cos_sin.shape[0])

    groups = num_heads // 8
    decode_offset = 2
    prefill_offset = decode_offset + decode_tokens + 1
    total_tokens = decode_tokens + prefill_tokens + 5
    sentinel = 77.0
    grouped_out = torch.full(
        (groups, total_tokens, 4096),
        sentinel,
        dtype=torch.bfloat16,
        device=device,
    )
    decode_workspace_bytes = deepseek_v41_mixed_sparse_workspace_size(
        decode_tokens, num_heads, swa_topk
    )
    prefill_workspace_bytes = deepseek_v41_mixed_sparse_workspace_size(
        prefill_tokens, num_heads, swa_topk
    )
    decode_workspace = torch.empty(
        decode_workspace_bytes, dtype=torch.uint8, device=device
    )
    prefill_workspace = torch.empty(
        prefill_workspace_bytes, dtype=torch.uint8, device=device
    )
    decode_reference_workspace = torch.empty_like(decode_workspace)
    prefill_reference_workspace = torch.empty_like(prefill_workspace)
    decode_reference_out = torch.empty_like(q_decode)
    prefill_reference_out = torch.empty_like(q_prefill)

    def run_fused():
        decode_result = _deepseek_v41_mixed_sparse_attention_with_inv_rope(
            q_decode,
            swa_cache,
            None,
            decode_slots,
            None,
            512**-0.5,
            sinks,
            positions=decode_positions,
            cos_sin=cos_sin,
            grouped_out=grouped_out,
            token_offset=decode_offset,
            workspace=decode_workspace,
        )
        prefill_result = _deepseek_v41_mixed_sparse_attention_with_inv_rope(
            q_prefill,
            swa_cache,
            None,
            prefill_slots,
            None,
            512**-0.5,
            sinks,
            positions=prefill_positions,
            cos_sin=cos_sin,
            grouped_out=grouped_out,
            token_offset=prefill_offset,
            workspace=prefill_workspace,
        )
        return decode_result, prefill_result

    run_fused()
    torch.cuda.synchronize()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        run_fused()

    tensors = (
        q_decode,
        q_prefill,
        swa_cache,
        decode_slots,
        prefill_slots,
        sinks,
        decode_positions,
        prefill_positions,
        cos_sin,
        grouped_out,
        decode_workspace,
        prefill_workspace,
    )
    pointers = tuple(tensor.data_ptr() for tensor in tensors)
    for replay in range(3):
        q_decode.copy_(torch.randn_like(q_decode))
        q_prefill.copy_(torch.randn_like(q_prefill))
        swa_kv.copy_(torch.randn_like(swa_kv))
        deepseek_v41_pack_swa_cache(swa_kv, write_slots, swa_cache)
        decode_slots.copy_(write_slots.roll(replay + 1).repeat(decode_tokens, 1))
        prefill_slots.copy_(write_slots.roll(3 * replay + 1).repeat(prefill_tokens, 1))
        if replay == 1:
            decode_slots.fill_(-1)
        else:
            decode_slots[:, replay::19] = -1
        if replay == 2:
            prefill_slots.fill_(-1)
        else:
            prefill_slots[:, replay::17] = -1
        decode_positions.copy_(
            (torch.arange(decode_tokens, device=device) * (replay + 2) + replay)
            % decode_cos_sin.shape[0]
        )
        prefill_positions.copy_(
            (torch.arange(prefill_tokens, device=device) * (replay + 3) + replay)
            % prefill_cos_sin.shape[0]
            + decode_cos_sin.shape[0]
        )
        sinks.copy_(
            torch.linspace(
                -2 + replay,
                2 + replay,
                num_heads,
                dtype=torch.float32,
                device=device,
            )
        )
        grouped_out.fill_(sentinel)

        graph.replay()
        torch.cuda.synchronize()

        deepseek_v41_mixed_sparse_attention(
            q_decode,
            swa_cache,
            None,
            decode_slots,
            None,
            512**-0.5,
            sinks,
            out=decode_reference_out,
            workspace=decode_reference_workspace,
        )
        deepseek_v41_mixed_sparse_attention(
            q_prefill,
            swa_cache,
            None,
            prefill_slots,
            None,
            512**-0.5,
            sinks,
            out=prefill_reference_out,
            workspace=prefill_reference_workspace,
        )
        expected_decode = _inverse_rope_grouped_reference(
            decode_reference_out, decode_positions, cos_sin
        )
        expected_prefill = _inverse_rope_grouped_reference(
            prefill_reference_out, prefill_positions, cos_sin
        )
        actual_decode = grouped_out[
            :, decode_offset : decode_offset + decode_tokens
        ].transpose(0, 1)
        actual_prefill = grouped_out[
            :, prefill_offset : prefill_offset + prefill_tokens
        ].transpose(0, 1)
        torch.testing.assert_close(actual_decode, expected_decode, rtol=0, atol=0)
        torch.testing.assert_close(actual_prefill, expected_prefill, rtol=0, atol=0)
        assert torch.all(grouped_out[:, :decode_offset] == sentinel)
        assert torch.all(
            grouped_out[:, decode_offset + decode_tokens : prefill_offset] == sentinel
        )
        assert torch.all(grouped_out[:, prefill_offset + prefill_tokens :] == sentinel)
        assert tuple(tensor.data_ptr() for tensor in tensors) == pointers


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
@pytest.mark.parametrize(
    ("bad_field", "match"),
    [
        ("positions", "positions"),
        ("cos_sin", "cos_sin"),
        ("groups", "eight heads per group"),
        ("token_offset", "token_offset"),
    ],
)
def test_v41_fused_inverse_rope_rejects_invalid_layout(bad_field, match):
    device = torch.device("cuda")
    q = torch.zeros(1, 8, 512, dtype=torch.bfloat16, device=device)
    swa_cache = torch.zeros(1, 32, 528, dtype=torch.uint8, device=device)
    swa_slots = torch.full((1, 1), -1, dtype=torch.int32, device=device)
    positions, cos_sin = _make_inverse_rope_inputs(1, device)
    grouped_out = torch.empty(1, 1, 4096, dtype=torch.bfloat16, device=device)
    token_offset = 0
    if bad_field == "positions":
        positions = positions.int()
    elif bad_field == "cos_sin":
        cos_sin = cos_sin[:, :-1].contiguous()
    elif bad_field == "groups":
        grouped_out = torch.empty(2, 1, 4096, dtype=torch.bfloat16, device=device)
    else:
        token_offset = 1

    with pytest.raises(ValueError, match=match):
        _deepseek_v41_mixed_sparse_attention_with_inv_rope(
            q,
            swa_cache,
            None,
            swa_slots,
            None,
            512**-0.5,
            positions=positions,
            cos_sin=cos_sin,
            grouped_out=grouped_out,
            token_offset=token_offset,
        )


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
@pytest.mark.parametrize("alias", ["q", "workspace"])
def test_v41_fused_inverse_rope_rejects_grouped_output_input_alias(alias):
    device = torch.device("cuda")
    shared = torch.empty(4096, dtype=torch.bfloat16, device=device)
    grouped_out = shared.view(1, 1, 4096)
    if alias == "q":
        q = shared.view(1, 8, 512)
    else:
        q = torch.zeros(1, 8, 512, dtype=torch.bfloat16, device=device)
    swa_cache = torch.zeros(1, 32, 528, dtype=torch.uint8, device=device)
    swa_slots = torch.full((1, 1), -1, dtype=torch.int32, device=device)
    positions, cos_sin = _make_inverse_rope_inputs(1, device)
    workspace_bytes = deepseek_v41_mixed_sparse_workspace_size(1, 8, 1)
    if alias == "workspace":
        workspace = grouped_out.view(torch.uint8).flatten()[:workspace_bytes]
    else:
        workspace = torch.empty(workspace_bytes, dtype=torch.uint8, device=device)

    with pytest.raises(ValueError, match=f"alias {alias}"):
        _deepseek_v41_mixed_sparse_attention_with_inv_rope(
            q,
            swa_cache,
            None,
            swa_slots,
            None,
            512**-0.5,
            positions=positions,
            cos_sin=cos_sin,
            grouped_out=grouped_out,
            token_offset=0,
            workspace=workspace,
        )
