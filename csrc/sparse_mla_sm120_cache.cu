// Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: BSD-3-Clause

#include <cuda_bf16.h>
#include <cuda_fp8.h>
#include <cuda_runtime.h>

#include "tvm_ffi_utils.h"

using tvm::ffi::Optional;

namespace flashinfer::sparse_mla_sm120_cache {

constexpr int kDNope = 512;
constexpr int kTileSize = 128;
constexpr int kNumTiles = 4;
constexpr int kScaleBytes = kNumTiles * static_cast<int>(sizeof(float));
constexpr int kBytesPerToken = kDNope + kScaleBytes;
constexpr float kFp8E4M3Max = 448.0f;

struct PagedKVLayout {
  int page_block_size;
  int64_t num_blocks;
  int64_t stride_block;
  int64_t stride_token;
};

inline PagedKVLayout parse_kv_layout(const TensorView& kv_cache) {
  CHECK_CUDA(kv_cache);
  TVM_FFI_ICHECK_EQ(kv_cache.dtype(), dl_uint8) << "kv_cache must be uint8";
  TVM_FFI_ICHECK_GE(kv_cache.ndim(), 2) << "kv_cache must have at least 2 dims";
  TVM_FFI_ICHECK_LE(kv_cache.ndim(), 4) << "kv_cache must have at most 4 dims";
  if (kv_cache.ndim() == 2) {
    TVM_FFI_ICHECK_EQ(kv_cache.size(1) % kBytesPerToken, 0)
        << "2D kv_cache width must be divisible by 528";
    return {static_cast<int>(kv_cache.size(1) / kBytesPerToken), kv_cache.size(0),
            kv_cache.stride(0), kBytesPerToken};
  }

  TVM_FFI_ICHECK_EQ(kv_cache.size(-1), kBytesPerToken)
      << "GLM NoPE cache last dim must be 528 bytes";
  TVM_FFI_ICHECK_EQ(kv_cache.stride(-1), 1) << "kv_cache last dim must be contiguous";
  if (kv_cache.ndim() == 3) {
    return {static_cast<int>(kv_cache.size(1)), kv_cache.size(0), kv_cache.stride(0),
            kv_cache.stride(1)};
  }

  if (kv_cache.size(1) == 1) {
    return {static_cast<int>(kv_cache.size(2)), kv_cache.size(0), kv_cache.stride(0),
            kv_cache.stride(2)};
  }
  TVM_FFI_ICHECK_EQ(kv_cache.size(2), 1)
      << "4D kv_cache must be HND [B,1,block,528] or NHD [B,block,1,528]";
  return {static_cast<int>(kv_cache.size(1)), kv_cache.size(0), kv_cache.stride(0),
          kv_cache.stride(1)};
}

__device__ __forceinline__ uint8_t fp8_e4m3_to_byte(float x) {
  const __nv_fp8_e4m3 fp8(x);
  return *reinterpret_cast<const uint8_t*>(&fp8);
}

__device__ __forceinline__ float byte_to_fp8_e4m3(uint8_t x) {
  const __nv_fp8_e4m3 fp8 = *reinterpret_cast<const __nv_fp8_e4m3*>(&x);
  return static_cast<float>(fp8);
}

__global__ void pack_glm_nope_kernel(const __nv_bfloat16* __restrict__ kv,
                                     const int64_t* __restrict__ slot_mapping,
                                     uint8_t* __restrict__ kv_cache, int num_tokens,
                                     int64_t kv_stride_token, int page_block_size,
                                     int64_t num_blocks, int64_t cache_stride_block,
                                     int64_t cache_stride_token) {
  const int token_idx = blockIdx.x;
  const int tile_idx = blockIdx.y;
  const int tid = threadIdx.x;
  if (token_idx >= num_tokens || tile_idx >= kNumTiles) {
    return;
  }

  const int64_t slot = slot_mapping[token_idx];
  if (slot < 0 || slot >= num_blocks * static_cast<int64_t>(page_block_size)) {
    return;
  }

  const __nv_bfloat16* src = kv + token_idx * kv_stride_token + tile_idx * kTileSize;
  float value = 0.0f;
  if (tid < kTileSize) {
    value = fabsf(__bfloat162float(src[tid]));
  }

  __shared__ float reduce[kTileSize];
  reduce[tid] = value;
  __syncthreads();
  for (int stride = kTileSize / 2; stride > 0; stride >>= 1) {
    if (tid < stride) {
      reduce[tid] = fmaxf(reduce[tid], reduce[tid + stride]);
    }
    __syncthreads();
  }

  const float scale = fmaxf(reduce[0], 1.0e-4f) / kFp8E4M3Max;
  const int64_t block = slot / page_block_size;
  const int64_t offset = slot - block * page_block_size;
  uint8_t* dst = kv_cache + block * cache_stride_block + offset * cache_stride_token;

  if (tid < kTileSize) {
    const float quantized = __bfloat162float(src[tid]) / scale;
    dst[tile_idx * kTileSize + tid] = fp8_e4m3_to_byte(quantized);
  }
  if (tid == 0) {
    reinterpret_cast<float*>(dst + kDNope)[tile_idx] = scale;
  }
}

template <typename StartT, typename SeqStartT>
__global__ void gather_glm_nope_kernel(const uint8_t* __restrict__ kv_cache,
                                       __nv_bfloat16* __restrict__ out,
                                       const int32_t* __restrict__ block_table,
                                       const StartT* __restrict__ workspace_starts,
                                       const SeqStartT* __restrict__ seq_starts,
                                       int batch_size, int max_blocks_per_seq,
                                       int64_t out_num_tokens, int64_t num_blocks,
                                       int page_block_size, int64_t cache_stride_block,
                                       int64_t cache_stride_token, int64_t out_stride_token) {
  const int batch_idx = blockIdx.x;
  const int dim = threadIdx.x;
  if (batch_idx >= batch_size || dim >= kDNope) {
    return;
  }

  const int64_t row_start = static_cast<int64_t>(workspace_starts[batch_idx]);
  const int64_t row_end = static_cast<int64_t>(workspace_starts[batch_idx + 1]);
  const int64_t safe_row_start = row_start > 0 ? row_start : 0;
  const int64_t safe_row_end = row_end < out_num_tokens ? row_end : out_num_tokens;
  if (safe_row_end <= safe_row_start) {
    return;
  }
  const int64_t seq_start =
      seq_starts == nullptr ? 0 : static_cast<int64_t>(seq_starts[batch_idx]);
  for (int64_t row = safe_row_start; row < safe_row_end; ++row) {
    const int64_t pos = seq_start + row - row_start;
    const int64_t logical_block = pos / page_block_size;
    const int token_offset = static_cast<int>(pos - logical_block * page_block_size);
    if (logical_block < 0 || logical_block >= max_blocks_per_seq) {
      out[row * out_stride_token + dim] = __float2bfloat16(0.0f);
      continue;
    }

    const int32_t physical_block =
        block_table[static_cast<int64_t>(batch_idx) * max_blocks_per_seq + logical_block];
    if (physical_block < 0 || static_cast<int64_t>(physical_block) >= num_blocks) {
      out[row * out_stride_token + dim] = __float2bfloat16(0.0f);
      continue;
    }

    const uint8_t* src =
        kv_cache + static_cast<int64_t>(physical_block) * cache_stride_block +
        static_cast<int64_t>(token_offset) * cache_stride_token;
    const int tile_idx = dim / kTileSize;
    const float scale = reinterpret_cast<const float*>(src + kDNope)[tile_idx];
    const float x = byte_to_fp8_e4m3(src[dim]) * scale;
    out[row * out_stride_token + dim] = __float2bfloat16(x);
  }
}

void SparseMlaSm120PackGlmNopeCache(TensorView kv, TensorView slot_mapping,
                                    TensorView kv_cache) {
  CHECK_CUDA(kv);
  CHECK_CUDA(slot_mapping);
  CHECK_DEVICE(kv, slot_mapping);
  CHECK_DEVICE(kv, kv_cache);
  TVM_FFI_ICHECK_EQ(kv.dtype(), dl_bfloat16) << "kv must be bf16";
  TVM_FFI_ICHECK_EQ(slot_mapping.dtype(), dl_int64) << "slot_mapping must be int64";
  TVM_FFI_ICHECK_EQ(kv.ndim(), 2) << "kv must be [num_tokens, 512]";
  TVM_FFI_ICHECK_EQ(slot_mapping.ndim(), 1) << "slot_mapping must be [num_tokens]";
  TVM_FFI_ICHECK_EQ(kv.size(1), kDNope) << "kv last dim must be 512";
  TVM_FFI_ICHECK_EQ(kv.stride(1), 1) << "kv last dim must be contiguous";
  TVM_FFI_ICHECK_LE(slot_mapping.size(0), kv.size(0))
      << "slot_mapping cannot contain more entries than kv tokens";

  const PagedKVLayout layout = parse_kv_layout(kv_cache);
  // vLLM may pad the projected KV tensor for CUDA graphs while keeping
  // slot_mapping at the actual token count.
  const int num_tokens = static_cast<int>(slot_mapping.size(0));
  if (num_tokens == 0) {
    return;
  }

  ffi::CUDADeviceGuard device_guard(kv.device().device_id);
  const cudaStream_t stream = get_stream(kv.device());
  const dim3 grid(num_tokens, kNumTiles);
  pack_glm_nope_kernel<<<grid, kTileSize, 0, stream>>>(
      static_cast<const __nv_bfloat16*>(kv.data_ptr()),
      static_cast<const int64_t*>(slot_mapping.data_ptr()),
      static_cast<uint8_t*>(kv_cache.data_ptr()), num_tokens, kv.stride(0),
      layout.page_block_size, layout.num_blocks, layout.stride_block, layout.stride_token);
  TVM_FFI_ICHECK_EQ(cudaPeekAtLastError(), cudaSuccess)
      << "sparse_mla_sm120_pack_glm_nope_cache launch failed";
}

template <typename StartT, typename SeqStartT>
void launch_gather(TensorView kv_cache, TensorView out, TensorView block_table,
                   TensorView workspace_starts, Optional<TensorView> seq_starts,
                   int64_t batch_size, const PagedKVLayout& layout, cudaStream_t stream) {
  const SeqStartT* seq_starts_ptr =
      seq_starts.has_value() ? static_cast<const SeqStartT*>(seq_starts.value().data_ptr())
                             : nullptr;
  gather_glm_nope_kernel<StartT, SeqStartT>
      <<<static_cast<int>(batch_size), kDNope, 0, stream>>>(
      static_cast<const uint8_t*>(kv_cache.data_ptr()),
      static_cast<__nv_bfloat16*>(out.data_ptr()),
      static_cast<const int32_t*>(block_table.data_ptr()),
      static_cast<const StartT*>(workspace_starts.data_ptr()), seq_starts_ptr,
      static_cast<int>(batch_size), static_cast<int>(block_table.size(1)), out.size(0),
      layout.num_blocks, layout.page_block_size, layout.stride_block, layout.stride_token,
      out.stride(0));
}

void SparseMlaSm120GatherGlmNopeCache(TensorView kv_cache, TensorView out,
                                      TensorView block_table, TensorView workspace_starts,
                                      int64_t batch_size, Optional<TensorView> seq_starts) {
  CHECK_CUDA(kv_cache);
  CHECK_CUDA(out);
  CHECK_CUDA(block_table);
  CHECK_CUDA(workspace_starts);
  CHECK_DEVICE(kv_cache, block_table);
  CHECK_DEVICE(kv_cache, workspace_starts);
  CHECK_DEVICE(kv_cache, out);
  if (seq_starts.has_value()) {
    CHECK_CUDA(seq_starts.value());
    CHECK_DEVICE(kv_cache, seq_starts.value());
  }
  TVM_FFI_ICHECK_EQ(block_table.dtype(), dl_int32) << "block_table must be int32";
  TVM_FFI_ICHECK(workspace_starts.dtype() == dl_int32 || workspace_starts.dtype() == dl_int64)
      << "workspace_starts must be int32 or int64";
  if (seq_starts.has_value()) {
    TVM_FFI_ICHECK(seq_starts.value().dtype() == dl_int32 ||
                   seq_starts.value().dtype() == dl_int64)
        << "seq_starts must be int32 or int64";
  }
  TVM_FFI_ICHECK_EQ(out.dtype(), dl_bfloat16) << "out must be bf16";
  TVM_FFI_ICHECK_EQ(block_table.ndim(), 2) << "block_table must be [num_seqs, max_blocks]";
  TVM_FFI_ICHECK_EQ(workspace_starts.ndim(), 1)
      << "workspace_starts must be [batch_size + 1]";
  TVM_FFI_ICHECK_EQ(out.ndim(), 2) << "out must be [num_tokens, 512]";
  TVM_FFI_ICHECK_EQ(out.size(1), kDNope) << "out last dim must be 512";
  TVM_FFI_ICHECK_EQ(out.stride(1), 1) << "out last dim must be contiguous";
  TVM_FFI_ICHECK_GE(batch_size, 0) << "batch_size must be non-negative";
  TVM_FFI_ICHECK_LE(batch_size, block_table.size(0))
      << "batch_size cannot exceed block_table.size(0)";
  TVM_FFI_ICHECK_GE(workspace_starts.size(0), batch_size + 1)
      << "workspace_starts must have at least batch_size + 1 elements";
  if (seq_starts.has_value()) {
    TVM_FFI_ICHECK_GE(seq_starts.value().size(0), batch_size)
        << "seq_starts must have at least batch_size elements";
  }

  const PagedKVLayout layout = parse_kv_layout(kv_cache);
  if (batch_size == 0 || out.size(0) == 0) {
    return;
  }

  ffi::CUDADeviceGuard device_guard(kv_cache.device().device_id);
  const cudaStream_t stream = get_stream(kv_cache.device());
  const bool starts_i64 = workspace_starts.dtype() == dl_int64;
  const bool seq_i64 = !seq_starts.has_value() || seq_starts.value().dtype() == dl_int64;
  if (starts_i64 && seq_i64) {
    launch_gather<int64_t, int64_t>(kv_cache, out, block_table, workspace_starts, seq_starts,
                                    batch_size, layout, stream);
  } else if (starts_i64) {
    launch_gather<int64_t, int32_t>(kv_cache, out, block_table, workspace_starts, seq_starts,
                                    batch_size, layout, stream);
  } else if (seq_i64) {
    launch_gather<int32_t, int64_t>(kv_cache, out, block_table, workspace_starts, seq_starts,
                                    batch_size, layout, stream);
  } else {
    launch_gather<int32_t, int32_t>(kv_cache, out, block_table, workspace_starts, seq_starts,
                                    batch_size, layout, stream);
  }
  TVM_FFI_ICHECK_EQ(cudaPeekAtLastError(), cudaSuccess)
      << "sparse_mla_sm120_gather_glm_nope_cache launch failed";
}

}  // namespace flashinfer::sparse_mla_sm120_cache

TVM_FFI_DLL_EXPORT_TYPED_FUNC(
    sparse_mla_sm120_pack_glm_nope_cache,
    flashinfer::sparse_mla_sm120_cache::SparseMlaSm120PackGlmNopeCache);
TVM_FFI_DLL_EXPORT_TYPED_FUNC(
    sparse_mla_sm120_gather_glm_nope_cache,
    flashinfer::sparse_mla_sm120_cache::SparseMlaSm120GatherGlmNopeCache);
