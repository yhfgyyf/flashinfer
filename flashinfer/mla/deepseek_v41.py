"""Native mixed sparse MLA for DeepSeek-V4.1 Flash."""

from __future__ import annotations

import functools
from dataclasses import dataclass

import torch

from ..api_logging import flashinfer_api
from ..trace.templates.deepseek_v41 import deepseek_v41_mixed_sparse_trace
from ..utils import register_custom_op, register_fake_op

DEEPSEEK_V41_SWA_FORMAT = "fp8_e4m3_ue8m0_g32"
DEEPSEEK_V41_GLOBAL_FORMAT = "fp4_e2m1_e4m3_g16"
DEEPSEEK_V41_SWA_ROW_BYTES = 528
DEEPSEEK_V41_GLOBAL_ROW_BYTES = 288
DEEPSEEK_V41_SWA_PAGE_SIZE = 32

_D_HEAD = 512
_CANDIDATE_TILE = 32
_UNIFIED_CANDIDATE_TILE = 16
_MAX_DECODE_SPLITS = 16


@dataclass(frozen=True)
class _PagedByteLayout:
    storage: torch.Tensor
    page_size: int
    page_stride: int
    row_stride: int


@dataclass(frozen=True)
class _InverseRopeOutput:
    positions: torch.Tensor
    cos_sin: torch.Tensor
    grouped_out: torch.Tensor
    token_offset: int


def _storage_view(cache: torch.Tensor, span_bytes: int) -> torch.Tensor:
    storage_bytes = cache.untyped_storage().nbytes()
    offset_bytes = cache.storage_offset() * cache.element_size()
    available_bytes = storage_bytes - offset_bytes
    if span_bytes < 0 or span_bytes > available_bytes:
        raise ValueError("cache layout exceeds its backing storage")
    return cache.as_strided((span_bytes,), (1,), cache.storage_offset())


def _paged_layout(
    cache: torch.Tensor,
    *,
    payload_bytes: int,
    expected_page_sizes: tuple[int, ...],
    page_size: int | None,
    page_stride_bytes: int | None,
    row_stride_bytes: int | None,
    name: str,
) -> _PagedByteLayout:
    if cache.dtype != torch.uint8 or not cache.is_cuda:
        raise ValueError(f"{name} must be a CUDA uint8 tensor")
    if cache.storage_offset() < 0:
        raise ValueError(f"{name} has an invalid storage offset")
    if cache.ndim == 3:
        if cache.shape[0] == 0 or cache.shape[1] == 0:
            raise ValueError(f"{name} must contain at least one cache row")
        inferred_page_size = int(cache.shape[1])
        inferred_row_stride = int(cache.stride(1))
        inferred_page_stride = int(cache.stride(0))
        if cache.stride(2) != 1 or cache.shape[2] < payload_bytes:
            raise ValueError(
                f"{name} must have contiguous byte rows at least "
                f"{payload_bytes} bytes wide"
            )
    elif cache.ndim == 2:
        if cache.shape[0] == 0:
            raise ValueError(f"{name} must contain at least one cache row")
        if cache.stride(1) != 1 or cache.shape[1] < payload_bytes:
            raise ValueError(
                f"{name} must be [rows, row_bytes>={payload_bytes}] with "
                "contiguous rows"
            )
        inferred_page_size = expected_page_sizes[0] if page_size is None else page_size
        inferred_row_stride = int(cache.stride(0))
        inferred_page_stride = inferred_page_size * inferred_row_stride
    elif cache.ndim == 1:
        if cache.stride(0) != 1:
            raise ValueError(f"1-D {name} storage must be contiguous")
        if page_size is None or page_stride_bytes is None or row_stride_bytes is None:
            raise ValueError(
                f"1-D {name} requires page_size, page_stride_bytes, and "
                "row_stride_bytes"
            )
        inferred_page_size = page_size
        inferred_page_stride = page_stride_bytes
        inferred_row_stride = row_stride_bytes
    else:
        raise ValueError(
            f"{name} must be 1-D storage, 2-D flat rows, or 3-D paged rows"
        )

    resolved_page_size = inferred_page_size if page_size is None else page_size
    resolved_row_stride = (
        inferred_row_stride if row_stride_bytes is None else row_stride_bytes
    )
    resolved_page_stride = (
        inferred_page_stride if page_stride_bytes is None else page_stride_bytes
    )
    if resolved_page_size not in expected_page_sizes:
        raise ValueError(
            f"{name} page_size must be one of {expected_page_sizes}, got "
            f"{resolved_page_size}"
        )
    if cache.ndim == 3 and resolved_page_size != cache.shape[1]:
        raise ValueError(f"{name} page_size does not match cache.shape[1]")
    if cache.ndim == 3 and (
        resolved_page_stride != inferred_page_stride
        or resolved_row_stride != inferred_row_stride
    ):
        raise ValueError(f"{name} stride arguments do not match its tensor strides")
    if cache.ndim == 2 and (
        resolved_row_stride != inferred_row_stride
        or resolved_page_stride != resolved_page_size * resolved_row_stride
    ):
        raise ValueError(f"2-D {name} must use a compact paged layout")
    if resolved_row_stride < payload_bytes:
        raise ValueError(
            f"{name} row stride is smaller than its {payload_bytes}B payload"
        )
    if resolved_page_stride < resolved_page_size * resolved_row_stride:
        raise ValueError(f"{name} page stride overlaps rows within a page")
    if cache.ndim == 3:
        last_slot = int(cache.shape[0]) * resolved_page_size - 1
    elif cache.ndim == 2:
        last_slot = int(cache.shape[0]) - 1
    else:
        last_slot = -1
    if last_slot >= 0:
        logical_span = (
            (last_slot // resolved_page_size) * resolved_page_stride
            + (last_slot % resolved_page_size) * resolved_row_stride
            + payload_bytes
        )
    else:
        logical_span = cache.numel()
    return _PagedByteLayout(
        _storage_view(cache, int(logical_span)),
        int(resolved_page_size),
        int(resolved_page_stride),
        int(resolved_row_stride),
    )


def _check_slots(slots: torch.Tensor, q: torch.Tensor, name: str) -> None:
    if not slots.is_cuda or slots.device != q.device:
        raise ValueError(f"{name} must be a CUDA tensor on q.device")
    if slots.dtype not in (torch.int32, torch.int64):
        raise ValueError(f"{name} must be int32 or int64")
    if slots.ndim != 2 or slots.shape[0] != q.shape[0]:
        raise ValueError(f"{name} must have shape [q.shape[0], K]")
    if not slots.is_contiguous():
        raise ValueError(f"{name} must be contiguous")


def _attention_num_splits(
    num_tokens: int, num_heads: int, swa_topk: int, global_topk: int
) -> int:
    if _attention_uses_unified_tiles(num_tokens, num_heads, swa_topk, global_topk):
        return (swa_topk + _UNIFIED_CANDIDATE_TILE - 1) // _UNIFIED_CANDIDATE_TILE + (
            global_topk + _UNIFIED_CANDIDATE_TILE - 1
        ) // _UNIFIED_CANDIDATE_TILE
    if num_tokens > 32:
        return 1
    swa_tiles = (swa_topk + _CANDIDATE_TILE - 1) // _CANDIDATE_TILE
    global_tiles = (global_topk + _CANDIDATE_TILE - 1) // _CANDIDATE_TILE
    candidate_splits = min(_MAX_DECODE_SPLITS, max(1, swa_tiles, global_tiles))
    head_tiles = (num_heads + 15) // 16
    occupancy_splits = (128 + num_tokens * head_tiles - 1) // (num_tokens * head_tiles)
    return min(candidate_splits, max(1, occupancy_splits))


def _attention_uses_unified_tiles(
    num_tokens: int, num_heads: int, swa_topk: int, global_topk: int
) -> bool:
    total_tiles = (swa_topk + _CANDIDATE_TILE - 1) // _CANDIDATE_TILE + (
        global_topk + _CANDIDATE_TILE - 1
    ) // _CANDIDATE_TILE
    return num_tokens == 1 and num_heads == 8 and global_topk > 0 and total_tiles <= 32


def deepseek_v41_mixed_sparse_workspace_size(
    num_tokens: int,
    num_heads: int,
    swa_topk: int,
    global_topk: int = 0,
) -> int:
    """Return workspace bytes for the native attention launch."""
    if num_tokens < 0 or swa_topk < 0 or global_topk < 0:
        raise ValueError("token and candidate counts must be non-negative")
    if num_heads not in (8, 16, 32):
        raise ValueError("num_heads must be one of {8,16,32}")
    if num_tokens == 0:
        return 0
    num_splits = _attention_num_splits(num_tokens, num_heads, swa_topk, global_topk)
    lse_bytes = num_tokens * num_splits * num_heads * 4
    if num_splits == 1:
        return lse_bytes
    partial_bytes = num_tokens * num_splits * num_heads * _D_HEAD * 2
    return partial_bytes + lse_bytes


def deepseek_v41_mixed_sparse_workspace_size_upper_bound(
    max_num_tokens: int,
    num_heads: int,
    min_swa_topk: int,
    max_swa_topk: int,
    global_topk: int = 0,
) -> int:
    """Return bytes sufficient for every supported shape in the given range."""
    if min_swa_topk < 0 or min_swa_topk > max_swa_topk:
        raise ValueError("SWA candidate bounds must satisfy 0 <= min <= max")
    if max_num_tokens < 0 or global_topk < 0:
        raise ValueError("token and candidate counts must be non-negative")
    if num_heads not in (8, 16, 32):
        raise ValueError("num_heads must be one of {8,16,32}")
    if max_num_tokens == 0:
        return 0

    token_counts = range(1, min(max_num_tokens, 32) + 1)
    if max_num_tokens > 32:
        token_counts = (*token_counts, max_num_tokens)
    min_tiles = (min_swa_topk + _CANDIDATE_TILE - 1) // _CANDIDATE_TILE
    max_tiles = (max_swa_topk + _CANDIDATE_TILE - 1) // _CANDIDATE_TILE
    swa_topks = {min_swa_topk, max_swa_topk}
    for num_tiles in range(min_tiles, min(max_tiles, 32) + 1):
        representative = 0 if num_tiles == 0 else (num_tiles - 1) * _CANDIDATE_TILE + 1
        if min_swa_topk <= representative <= max_swa_topk:
            swa_topks.add(representative)
    if num_heads == 8 and global_topk > 0:
        global_tiles = (global_topk + _CANDIDATE_TILE - 1) // _CANDIDATE_TILE
        max_unified_swa_topk = max(0, 32 - global_tiles) * _CANDIDATE_TILE
        unified_end = min(max_swa_topk, max_unified_swa_topk)
        if unified_end >= min_swa_topk:
            swa_topks.add(unified_end)
            first_unified_tile = (
                min_swa_topk + _UNIFIED_CANDIDATE_TILE - 1
            ) // _UNIFIED_CANDIDATE_TILE
            last_unified_tile = (
                unified_end + _UNIFIED_CANDIDATE_TILE - 1
            ) // _UNIFIED_CANDIDATE_TILE
            for num_tiles in range(first_unified_tile, last_unified_tile + 1):
                representative = max(
                    min_swa_topk,
                    (num_tiles - 1) * _UNIFIED_CANDIDATE_TILE + 1,
                )
                swa_topks.add(representative)
    return max(
        deepseek_v41_mixed_sparse_workspace_size(
            num_tokens, num_heads, swa_topk, global_topk
        )
        for num_tokens in token_counts
        for swa_topk in swa_topks
    )


@functools.cache
def _cache_ops():
    from ..jit.deepseek_v41_sparse import gen_deepseek_v41_cache_module

    module = gen_deepseek_v41_cache_module().build_and_load()

    @register_custom_op(
        "flashinfer::deepseek_v41_pack_swa_cache", mutates_args=("cache",)
    )
    def pack_swa(kv, slots, cache, page_size, page_stride, row_stride):
        module.deepseek_v41_pack_swa_cache(
            kv, slots, cache, page_size, page_stride, row_stride
        )

    @register_fake_op("flashinfer::deepseek_v41_pack_swa_cache")
    def _fake_swa(*_args, **_kwargs):
        return None

    @register_custom_op(
        "flashinfer::deepseek_v41_pack_global_cache", mutates_args=("cache",)
    )
    def pack_global(kv, slots, cache, page_size, page_stride, row_stride):
        module.deepseek_v41_pack_global_cache(
            kv, slots, cache, page_size, page_stride, row_stride
        )

    @register_fake_op("flashinfer::deepseek_v41_pack_global_cache")
    def _fake_global(*_args, **_kwargs):
        return None

    return pack_swa, pack_global


@functools.cache
def _attention_op():
    from ..jit.deepseek_v41_sparse import gen_deepseek_v41_attention_module

    module = gen_deepseek_v41_attention_module().build_and_load()

    @register_custom_op(
        "flashinfer::deepseek_v41_mixed_sparse_attention_native",
        mutates_args=("partial_out", "partial_lse", "out"),
    )
    def attention(
        q: torch.Tensor,
        swa_cache: torch.Tensor,
        global_cache: torch.Tensor,
        swa_slots: torch.Tensor,
        global_slots: torch.Tensor,
        sinks: torch.Tensor,
        partial_out: torch.Tensor,
        partial_lse: torch.Tensor,
        out: torch.Tensor,
        sm_scale: float,
        num_splits: int,
        has_global: bool,
        unified_tiles: bool,
        swa_page_size: int,
        swa_page_stride: int,
        swa_row_stride: int,
        global_page_size: int,
        global_page_stride: int,
        global_row_stride: int,
    ) -> None:
        module.deepseek_v41_mixed_sparse_attention(
            q,
            swa_cache,
            global_cache,
            swa_slots,
            global_slots,
            sinks,
            partial_out,
            partial_lse,
            out,
            sm_scale,
            num_splits,
            has_global,
            unified_tiles,
            swa_page_size,
            swa_page_stride,
            swa_row_stride,
            global_page_size,
            global_page_stride,
            global_row_stride,
        )

    @register_fake_op("flashinfer::deepseek_v41_mixed_sparse_attention_native")
    def _fake_attention(*_args, **_kwargs) -> None:
        return None

    return attention


@functools.cache
def _attention_with_inv_rope_op():
    from ..jit.deepseek_v41_sparse import gen_deepseek_v41_attention_module

    module = gen_deepseek_v41_attention_module().build_and_load()

    @register_custom_op(
        "flashinfer::deepseek_v41_mixed_sparse_attention_with_inv_rope_native",
        mutates_args=("partial_out", "partial_lse", "out", "grouped_out"),
    )
    def attention_with_inv_rope(
        q: torch.Tensor,
        swa_cache: torch.Tensor,
        global_cache: torch.Tensor,
        swa_slots: torch.Tensor,
        global_slots: torch.Tensor,
        sinks: torch.Tensor,
        partial_out: torch.Tensor,
        partial_lse: torch.Tensor,
        out: torch.Tensor,
        sm_scale: float,
        num_splits: int,
        has_global: bool,
        unified_tiles: bool,
        swa_page_size: int,
        swa_page_stride: int,
        swa_row_stride: int,
        global_page_size: int,
        global_page_stride: int,
        global_row_stride: int,
        positions: torch.Tensor,
        cos_sin: torch.Tensor,
        grouped_out: torch.Tensor,
        token_offset: int,
    ) -> None:
        module.deepseek_v41_mixed_sparse_attention_with_inv_rope(
            q,
            swa_cache,
            global_cache,
            swa_slots,
            global_slots,
            sinks,
            partial_out,
            partial_lse,
            out,
            sm_scale,
            num_splits,
            has_global,
            unified_tiles,
            swa_page_size,
            swa_page_stride,
            swa_row_stride,
            global_page_size,
            global_page_stride,
            global_row_stride,
            positions,
            cos_sin,
            grouped_out,
            token_offset,
        )

    @register_fake_op(
        "flashinfer::deepseek_v41_mixed_sparse_attention_with_inv_rope_native"
    )
    def _fake_attention_with_inv_rope(*_args, **_kwargs) -> None:
        return None

    return attention_with_inv_rope


def _validate_inverse_rope_layout(
    epilogue: _InverseRopeOutput, q: torch.Tensor
) -> None:
    positions = epilogue.positions
    if (
        positions.dtype != torch.int64
        or positions.shape != (q.shape[0],)
        or not positions.is_cuda
        or positions.device != q.device
        or not positions.is_contiguous()
    ):
        raise ValueError("positions must be contiguous CUDA int64 [T] on q.device")
    cos_sin = epilogue.cos_sin
    if (
        cos_sin.dtype != torch.float32
        or cos_sin.ndim != 2
        or cos_sin.shape[0] == 0
        or cos_sin.shape[1] != 64
        or not cos_sin.is_cuda
        or cos_sin.device != q.device
        or not cos_sin.is_contiguous()
    ):
        raise ValueError("cos_sin must be contiguous CUDA float32 [L, 64] on q.device")
    grouped_out = epilogue.grouped_out
    if (
        grouped_out.dtype != torch.bfloat16
        or grouped_out.ndim != 3
        or grouped_out.shape[0] == 0
        or not grouped_out.is_cuda
        or grouped_out.device != q.device
        or not grouped_out.is_contiguous()
    ):
        raise ValueError("grouped_out must be contiguous CUDA bfloat16 [G, T, D]")
    groups = int(grouped_out.shape[0])
    if q.shape[1] % groups != 0 or q.shape[1] // groups != 8:
        raise ValueError("fused inverse RoPE requires exactly eight heads per group")
    if grouped_out.shape[2] != 8 * _D_HEAD:
        raise ValueError("grouped_out.shape[2] must be 4096")
    if isinstance(epilogue.token_offset, bool) or not isinstance(
        epilogue.token_offset, int
    ):
        raise ValueError("token_offset must be an int")
    if (
        epilogue.token_offset < 0
        or epilogue.token_offset + q.shape[0] > grouped_out.shape[1]
    ):
        raise ValueError("token_offset and T exceed grouped_out token capacity")


def _check_no_storage_alias(
    grouped_out: torch.Tensor, operands: tuple[tuple[str, torch.Tensor], ...]
) -> None:
    grouped_storage = grouped_out.untyped_storage().data_ptr()
    for name, operand in operands:
        if grouped_storage == operand.untyped_storage().data_ptr():
            raise ValueError(f"grouped_out must not alias {name}")


def _pack(
    kv: torch.Tensor,
    slots: torch.Tensor,
    cache: torch.Tensor,
    *,
    global_cache: bool,
    page_size: int | None,
    page_stride_bytes: int | None,
    row_stride_bytes: int | None,
) -> None:
    if kv.dtype != torch.bfloat16 or kv.ndim != 2 or kv.shape[1] != 512:
        raise ValueError("kv must be bfloat16 [T, 512]")
    if not kv.is_cuda or not kv.is_contiguous():
        raise ValueError("kv must be contiguous CUDA storage")
    if not cache.is_cuda or cache.device != kv.device:
        raise ValueError("cache must be a CUDA tensor on kv.device")
    if slots.ndim != 1 or slots.shape[0] > kv.shape[0]:
        raise ValueError("slots must be [T] and no longer than kv")
    if (
        not slots.is_cuda
        or slots.device != kv.device
        or slots.dtype not in (torch.int32, torch.int64)
        or not slots.is_contiguous()
    ):
        raise ValueError("slots must be contiguous CUDA int32/int64 on kv.device")
    expected = (64, 128) if global_cache else (32,)
    payload = (
        DEEPSEEK_V41_GLOBAL_ROW_BYTES if global_cache else DEEPSEEK_V41_SWA_ROW_BYTES
    )
    layout = _paged_layout(
        cache,
        payload_bytes=payload,
        expected_page_sizes=expected,
        page_size=page_size,
        page_stride_bytes=page_stride_bytes,
        row_stride_bytes=row_stride_bytes,
        name="global_cache" if global_cache else "swa_cache",
    )
    op = _cache_ops()[1 if global_cache else 0]
    op(
        kv,
        slots,
        layout.storage,
        layout.page_size,
        layout.page_stride,
        layout.row_stride,
    )


def deepseek_v41_pack_swa_cache(
    kv: torch.Tensor,
    slots: torch.Tensor,
    cache: torch.Tensor,
    *,
    page_size: int | None = None,
    page_stride_bytes: int | None = None,
    row_stride_bytes: int | None = None,
) -> None:
    """Quantize post-RoPE BF16 K to the addressed 528B SWA cache rows."""
    _pack(
        kv,
        slots,
        cache,
        global_cache=False,
        page_size=page_size,
        page_stride_bytes=page_stride_bytes,
        row_stride_bytes=row_stride_bytes,
    )


def deepseek_v41_pack_global_cache(
    kv: torch.Tensor,
    slots: torch.Tensor,
    cache: torch.Tensor,
    *,
    page_size: int | None = None,
    page_stride_bytes: int | None = None,
    row_stride_bytes: int | None = None,
) -> None:
    """Quantize post-RoPE BF16 K to the addressed 288B global cache rows."""
    _pack(
        kv,
        slots,
        cache,
        global_cache=True,
        page_size=page_size,
        page_stride_bytes=page_stride_bytes,
        row_stride_bytes=row_stride_bytes,
    )


def _deepseek_v41_mixed_sparse_attention_impl(
    q: torch.Tensor,
    swa_cache: torch.Tensor,
    global_cache: torch.Tensor | None,
    swa_slots: torch.Tensor,
    global_slots: torch.Tensor | None,
    sm_scale: float,
    sinks: torch.Tensor | None = None,
    *,
    swa_page_size: int | None = None,
    swa_page_stride_bytes: int | None = None,
    swa_row_stride_bytes: int | None = None,
    global_page_size: int | None = None,
    global_page_stride_bytes: int | None = None,
    global_row_stride_bytes: int | None = None,
    out: torch.Tensor | None = None,
    workspace: torch.Tensor | None = None,
    inverse_rope_output: _InverseRopeOutput | None = None,
) -> torch.Tensor:
    """Run native BF16-Q attention without expanding either packed cache.

    ``swa_slots`` and ``global_slots`` contain physical token slots. ``-1`` and
    addresses outside the backing storage are masked. The page/row stride
    arguments preserve allocator padding between pages.
    """
    if q.dtype != torch.bfloat16 or q.ndim != 3 or q.shape[-1] != 512:
        raise ValueError("q must be bfloat16 [T, H, 512]")
    if (
        not q.is_cuda
        or not q.is_contiguous()
        or q.shape[0] == 0
        or q.shape[1] not in (8, 16, 32)
    ):
        raise ValueError("q must be contiguous CUDA storage with H in {8,16,32}")
    if torch.cuda.get_device_capability(q.device) not in ((8, 9), (12, 0)):
        raise ValueError("DeepSeek-V4.1 mixed sparse attention requires SM89 or SM120")
    if inverse_rope_output is not None:
        _validate_inverse_rope_layout(inverse_rope_output, q)
    if not swa_cache.is_cuda or swa_cache.device != q.device:
        raise ValueError("swa_cache must be a CUDA tensor on q.device")
    _check_slots(swa_slots, q, "swa_slots")
    swa = _paged_layout(
        swa_cache,
        payload_bytes=DEEPSEEK_V41_SWA_ROW_BYTES,
        expected_page_sizes=(DEEPSEEK_V41_SWA_PAGE_SIZE,),
        page_size=swa_page_size,
        page_stride_bytes=swa_page_stride_bytes,
        row_stride_bytes=swa_row_stride_bytes,
        name="swa_cache",
    )
    if global_slots is None:
        if global_cache is not None:
            raise ValueError("global_cache and global_slots must be supplied together")
        has_global = False
        glob = swa
        global_slots = swa_slots[:, :0]
    else:
        _check_slots(global_slots, q, "global_slots")
        has_global = global_slots.shape[1] > 0
        if has_global and global_cache is None:
            raise ValueError("global_cache and global_slots must be supplied together")
    if has_global:
        assert global_cache is not None
        if not global_cache.is_cuda or global_cache.device != q.device:
            raise ValueError("global_cache must be a CUDA tensor on q.device")
        glob = _paged_layout(
            global_cache,
            payload_bytes=DEEPSEEK_V41_GLOBAL_ROW_BYTES,
            expected_page_sizes=(64, 128),
            page_size=global_page_size,
            page_stride_bytes=global_page_stride_bytes,
            row_stride_bytes=global_row_stride_bytes,
            name="global_cache",
        )
    elif global_slots.shape[1] == 0:
        if global_cache is not None and (
            not global_cache.is_cuda or global_cache.device != q.device
        ):
            raise ValueError("global_cache must be a CUDA tensor on q.device")
        glob = swa

    if sinks is None:
        sinks = torch.full(
            (q.shape[1],), -float("inf"), dtype=torch.float32, device=q.device
        )
    if (
        sinks.dtype != torch.float32
        or sinks.shape != (q.shape[1],)
        or not sinks.is_cuda
        or sinks.device != q.device
        or not sinks.is_contiguous()
    ):
        raise ValueError("sinks must be contiguous CUDA float32 [H] on q.device")
    if out is None:
        if inverse_rope_output is None:
            out = torch.empty_like(q)
        else:
            out = inverse_rope_output.grouped_out.view(-1)[: q.numel()].view_as(q)
    if (
        out.dtype != q.dtype
        or out.shape != q.shape
        or not out.is_cuda
        or out.device != q.device
        or not out.is_contiguous()
    ):
        raise ValueError(
            "out must be contiguous CUDA bfloat16 on q.device with q.shape"
        )
    global_topk = int(global_slots.shape[1]) if has_global else 0
    num_splits = _attention_num_splits(
        int(q.shape[0]),
        int(q.shape[1]),
        int(swa_slots.shape[1]),
        global_topk,
    )
    unified_tiles = _attention_uses_unified_tiles(
        int(q.shape[0]),
        int(q.shape[1]),
        int(swa_slots.shape[1]),
        global_topk,
    )
    workspace_bytes = deepseek_v41_mixed_sparse_workspace_size(
        int(q.shape[0]),
        int(q.shape[1]),
        int(swa_slots.shape[1]),
        global_topk,
    )
    if workspace is None:
        workspace = torch.empty(workspace_bytes, dtype=torch.uint8, device=q.device)
    if (
        workspace.dtype != torch.uint8
        or not workspace.is_cuda
        or workspace.device != q.device
        or not workspace.is_contiguous()
        or workspace.storage_offset() % 4 != 0
        or workspace.numel() < workspace_bytes
    ):
        raise ValueError(
            f"workspace must be aligned contiguous CUDA uint8 with at least "
            f"{workspace_bytes} bytes on q.device"
        )

    lse_elements = int(q.shape[0]) * num_splits * int(q.shape[1])
    if num_splits == 1:
        partial_out = out.unsqueeze(1)
        partial_lse = (
            workspace[: lse_elements * 4]
            .view(torch.float32)
            .view(q.shape[0], 1, q.shape[1])
        )
    else:
        partial_elements = int(q.shape[0]) * num_splits * int(q.shape[1]) * _D_HEAD
        partial_bytes = partial_elements * 2
        partial_out = (
            workspace[:partial_bytes]
            .view(torch.bfloat16)
            .view(q.shape[0], num_splits, q.shape[1], _D_HEAD)
        )
        partial_lse = (
            workspace[partial_bytes : partial_bytes + lse_elements * 4]
            .view(torch.float32)
            .view(q.shape[0], num_splits, q.shape[1])
        )

    attention_args = (
        q,
        swa.storage,
        glob.storage,
        swa_slots,
        global_slots,
        sinks,
        partial_out,
        partial_lse,
        out,
        float(sm_scale),
        num_splits,
        has_global,
        unified_tiles,
        swa.page_size,
        swa.page_stride,
        swa.row_stride,
        glob.page_size,
        glob.page_stride,
        glob.row_stride,
    )
    with torch.cuda.device(q.device):
        if inverse_rope_output is None:
            _attention_op()(*attention_args)
        else:
            _check_no_storage_alias(
                inverse_rope_output.grouped_out,
                (
                    ("q", q),
                    ("swa_cache", swa.storage),
                    ("global_cache", glob.storage),
                    ("swa_slots", swa_slots),
                    ("global_slots", global_slots),
                    ("sinks", sinks),
                    ("positions", inverse_rope_output.positions),
                    ("cos_sin", inverse_rope_output.cos_sin),
                    ("workspace", workspace),
                ),
            )
            _attention_with_inv_rope_op()(
                *attention_args,
                inverse_rope_output.positions,
                inverse_rope_output.cos_sin,
                inverse_rope_output.grouped_out,
                inverse_rope_output.token_offset,
            )
    return out


@flashinfer_api(trace=deepseek_v41_mixed_sparse_trace)
def deepseek_v41_mixed_sparse_attention(
    q: torch.Tensor,
    swa_cache: torch.Tensor,
    global_cache: torch.Tensor | None,
    swa_slots: torch.Tensor,
    global_slots: torch.Tensor | None,
    sm_scale: float,
    sinks: torch.Tensor | None = None,
    *,
    swa_page_size: int | None = None,
    swa_page_stride_bytes: int | None = None,
    swa_row_stride_bytes: int | None = None,
    global_page_size: int | None = None,
    global_page_stride_bytes: int | None = None,
    global_row_stride_bytes: int | None = None,
    out: torch.Tensor | None = None,
    workspace: torch.Tensor | None = None,
) -> torch.Tensor:
    """Run native BF16-Q attention without expanding either packed cache.

    ``swa_slots`` and ``global_slots`` contain physical token slots. ``-1`` and
    addresses outside the backing storage are masked. The page/row stride
    arguments preserve allocator padding between pages.
    """
    return _deepseek_v41_mixed_sparse_attention_impl(
        q,
        swa_cache,
        global_cache,
        swa_slots,
        global_slots,
        sm_scale,
        sinks,
        swa_page_size=swa_page_size,
        swa_page_stride_bytes=swa_page_stride_bytes,
        swa_row_stride_bytes=swa_row_stride_bytes,
        global_page_size=global_page_size,
        global_page_stride_bytes=global_page_stride_bytes,
        global_row_stride_bytes=global_row_stride_bytes,
        out=out,
        workspace=workspace,
    )


def _deepseek_v41_mixed_sparse_attention_with_inv_rope(
    q: torch.Tensor,
    swa_cache: torch.Tensor,
    global_cache: torch.Tensor | None,
    swa_slots: torch.Tensor,
    global_slots: torch.Tensor | None,
    sm_scale: float,
    sinks: torch.Tensor | None = None,
    *,
    positions: torch.Tensor,
    cos_sin: torch.Tensor,
    grouped_out: torch.Tensor,
    token_offset: int,
    swa_page_size: int | None = None,
    swa_page_stride_bytes: int | None = None,
    swa_row_stride_bytes: int | None = None,
    global_page_size: int | None = None,
    global_page_stride_bytes: int | None = None,
    global_row_stride_bytes: int | None = None,
    out: torch.Tensor | None = None,
    workspace: torch.Tensor | None = None,
) -> torch.Tensor:
    """Run attention and write inverse-RoPE output in grouped layout."""
    inverse_rope_output = _InverseRopeOutput(
        positions=positions,
        cos_sin=cos_sin,
        grouped_out=grouped_out,
        token_offset=token_offset,
    )
    _deepseek_v41_mixed_sparse_attention_impl(
        q,
        swa_cache,
        global_cache,
        swa_slots,
        global_slots,
        sm_scale,
        sinks,
        swa_page_size=swa_page_size,
        swa_page_stride_bytes=swa_page_stride_bytes,
        swa_row_stride_bytes=swa_row_stride_bytes,
        global_page_size=global_page_size,
        global_page_stride_bytes=global_page_stride_bytes,
        global_row_stride_bytes=global_row_stride_bytes,
        out=out,
        workspace=workspace,
        inverse_rope_output=inverse_rope_output,
    )
    token_end = token_offset + q.shape[0]
    return grouped_out[:, token_offset:token_end].transpose(0, 1)
