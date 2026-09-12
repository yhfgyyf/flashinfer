// Copyright (c) 2026 FlashInfer contributors.
// SPDX-License-Identifier: Apache-2.0

#include <cuda_bf16.h>
#include <cuda_fp8.h>
#include <cuda_runtime.h>

#include "tvm_ffi_utils.h"

namespace flashinfer::deepseek_v41 {

constexpr int kDim = 512;
constexpr int kSwaGroup = 32;
constexpr int kGlobalGroup = 16;
constexpr int kSwaRowBytes = 528;
constexpr int kGlobalRowBytes = 288;
constexpr float kFp8Max = 448.0f;
constexpr float kFp4Max = 6.0f;

__device__ __forceinline__ float warp_absmax(float x) {
#pragma unroll
  for (int delta = 16; delta > 0; delta >>= 1) {
    x = fmaxf(x, __shfl_down_sync(0xffffffff, x, delta));
  }
  return __shfl_sync(0xffffffff, x, 0);
}

__device__ __forceinline__ float ceil_pow2(float x) {
  uint32_t bits = __float_as_uint(x);
  if (bits & 0x007fffffU) bits = (bits + 0x00800000U) & 0x7f800000U;
  return __uint_as_float(bits);
}

__device__ __forceinline__ uint8_t fp8_bits(float x) {
  __nv_fp8_e4m3 v(x);
  return v.__x;
}

// Software E2M1 RNE is used on both Ada and Blackwell.  The alternating
// strict/non-strict boundaries implement ties-to-even for the representable
// magnitudes 0, .5, 1, 1.5, 2, 3, 4, and 6.
__device__ __forceinline__ uint8_t fp4_bits(float x) {
  const bool negative = signbit(x);
  const float a = fminf(fabsf(x), kFp4Max);
  uint8_t code;
  if (a <= 0.25f)
    code = 0;
  else if (a < 0.75f)
    code = 1;
  else if (a <= 1.25f)
    code = 2;
  else if (a < 1.75f)
    code = 3;
  else if (a <= 2.5f)
    code = 4;
  else if (a < 3.5f)
    code = 5;
  else if (a <= 5.0f)
    code = 6;
  else
    code = 7;
  return code | (negative ? 0x8 : 0);
}

template <typename SlotT>
__global__ void pack_swa_kernel(const __nv_bfloat16* __restrict__ kv,
                                const SlotT* __restrict__ slots,
                                uint8_t* __restrict__ cache, int num_tokens,
                                int64_t kv_stride, int64_t cache_nbytes,
                                int page_size, int64_t page_stride,
                                int64_t row_stride) {
  const int token = blockIdx.x;
  const int group = blockIdx.y;
  const int lane = threadIdx.x;
  if (token >= num_tokens) return;
  const int64_t slot = static_cast<int64_t>(slots[token]);
  const int64_t row_offset = (slot / page_size) * page_stride +
                             (slot % page_size) * row_stride;
  if (slot < 0 || row_offset < 0 || row_offset + kSwaRowBytes > cache_nbytes) return;

  const int d = group * kSwaGroup + lane;
  const float x = __bfloat162float(kv[token * kv_stride + d]);
  const float amax = warp_absmax(fabsf(x));
  const float scale = ceil_pow2(fmaxf(amax, 1.0e-4f) / kFp8Max);
  uint8_t* row = cache + row_offset;
  const float scaled = __fdiv_rn(x, scale);
  row[d] = fp8_bits(fmaxf(-kFp8Max, fminf(kFp8Max, scaled)));
  if (lane == 0) row[kDim + group] = (__float_as_uint(scale) >> 23) & 0xff;
}

template <typename SlotT>
__global__ void pack_global_kernel(const __nv_bfloat16* __restrict__ kv,
                                   const SlotT* __restrict__ slots,
                                   uint8_t* __restrict__ cache, int num_tokens,
                                   int64_t kv_stride, int64_t cache_nbytes,
                                   int page_size, int64_t page_stride,
                                   int64_t row_stride) {
  const int token = blockIdx.x;
  const int group = blockIdx.y;
  const int lane = threadIdx.x;
  if (token >= num_tokens) return;
  const int64_t slot = static_cast<int64_t>(slots[token]);
  const int64_t row_offset = (slot / page_size) * page_stride +
                             (slot % page_size) * row_stride;
  if (slot < 0 || row_offset < 0 || row_offset + kGlobalRowBytes > cache_nbytes) return;

  const int d = group * kGlobalGroup + lane;
  float x = lane < kGlobalGroup
                ? __bfloat162float(kv[token * kv_stride + d])
                : 0.0f;
  const float amax = warp_absmax(fabsf(x));
  const float raw_scale = fmaxf(amax, kFp4Max * 0x1p-9f) / kFp4Max;
  const uint8_t scale_bits = fp8_bits(raw_scale);
  const __nv_fp8_e4m3 scale_fp8 = *reinterpret_cast<const __nv_fp8_e4m3*>(&scale_bits);
  const float scale = static_cast<float>(scale_fp8);
  uint8_t* row = cache + row_offset;
  if (lane < kGlobalGroup / 2) {
    const int d0 = group * kGlobalGroup + lane * 2;
    const float x0 = __bfloat162float(kv[token * kv_stride + d0]);
    const float x1 = __bfloat162float(kv[token * kv_stride + d0 + 1]);
    row[d0 / 2] = fp4_bits(__fdiv_rn(x0, scale)) |
                  (fp4_bits(__fdiv_rn(x1, scale)) << 4);
  }
  if (lane == 0) row[kDim / 2 + group] = scale_bits;
}

template <typename SlotT>
void launch_swa(TensorView kv, TensorView slots, TensorView cache, int page_size,
                int64_t page_stride, int64_t row_stride, cudaStream_t stream) {
  pack_swa_kernel<<<dim3(slots.size(0), kDim / kSwaGroup), 32, 0, stream>>>(
      static_cast<const __nv_bfloat16*>(kv.data_ptr()),
      static_cast<const SlotT*>(slots.data_ptr()), static_cast<uint8_t*>(cache.data_ptr()),
      static_cast<int>(slots.size(0)), kv.stride(0), cache.numel(), page_size,
      page_stride, row_stride);
}

template <typename SlotT>
void launch_global(TensorView kv, TensorView slots, TensorView cache, int page_size,
                   int64_t page_stride, int64_t row_stride, cudaStream_t stream) {
  pack_global_kernel<<<dim3(slots.size(0), kDim / kGlobalGroup), 32, 0, stream>>>(
      static_cast<const __nv_bfloat16*>(kv.data_ptr()),
      static_cast<const SlotT*>(slots.data_ptr()), static_cast<uint8_t*>(cache.data_ptr()),
      static_cast<int>(slots.size(0)), kv.stride(0), cache.numel(), page_size,
      page_stride, row_stride);
}

template <bool Global>
void pack_cache(TensorView kv, TensorView slots, TensorView cache, int64_t page_size,
                int64_t page_stride, int64_t row_stride) {
  CHECK_CUDA(kv);
  CHECK_CUDA(slots);
  CHECK_CUDA(cache);
  CHECK_DEVICE(kv, slots);
  CHECK_DEVICE(kv, cache);
  TVM_FFI_ICHECK_EQ(kv.dtype(), dl_bfloat16) << "kv must be bfloat16";
  TVM_FFI_ICHECK(slots.dtype() == dl_int32 || slots.dtype() == dl_int64)
      << "slots must be int32 or int64";
  TVM_FFI_ICHECK_EQ(cache.dtype(), dl_uint8) << "cache must be uint8";
  TVM_FFI_ICHECK_EQ(kv.ndim(), 2) << "kv must be [T, 512]";
  TVM_FFI_ICHECK_EQ(kv.size(1), kDim) << "kv must be [T, 512]";
  TVM_FFI_ICHECK_EQ(kv.stride(1), 1) << "kv inner dimension must be contiguous";
  TVM_FFI_ICHECK_EQ(slots.ndim(), 1) << "slots must be [T]";
  TVM_FFI_ICHECK_LE(slots.size(0), kv.size(0));
  constexpr int kPayload = Global ? kGlobalRowBytes : kSwaRowBytes;
  TVM_FFI_ICHECK_GT(page_size, 0);
  TVM_FFI_ICHECK_GE(row_stride, kPayload);
  TVM_FFI_ICHECK_GE(page_stride, page_size * row_stride);
  if (slots.size(0) == 0) return;
  ffi::CUDADeviceGuard guard(kv.device().device_id);
  const cudaStream_t stream = get_stream(kv.device());
  if (slots.dtype() == dl_int32) {
    if constexpr (Global)
      launch_global<int32_t>(kv, slots, cache, page_size, page_stride, row_stride, stream);
    else
      launch_swa<int32_t>(kv, slots, cache, page_size, page_stride, row_stride, stream);
  } else {
    if constexpr (Global)
      launch_global<int64_t>(kv, slots, cache, page_size, page_stride, row_stride, stream);
    else
      launch_swa<int64_t>(kv, slots, cache, page_size, page_stride, row_stride, stream);
  }
  TVM_FFI_ICHECK_EQ(cudaPeekAtLastError(), cudaSuccess) << "DeepSeek-V4.1 cache pack failed";
}

void PackSwa(TensorView kv, TensorView slots, TensorView cache, int64_t page_size,
             int64_t page_stride, int64_t row_stride) {
  pack_cache<false>(kv, slots, cache, page_size, page_stride, row_stride);
}

void PackGlobal(TensorView kv, TensorView slots, TensorView cache, int64_t page_size,
                int64_t page_stride, int64_t row_stride) {
  pack_cache<true>(kv, slots, cache, page_size, page_stride, row_stride);
}

}  // namespace flashinfer::deepseek_v41

TVM_FFI_DLL_EXPORT_TYPED_FUNC(deepseek_v41_pack_swa_cache,
                              flashinfer::deepseek_v41::PackSwa);
TVM_FFI_DLL_EXPORT_TYPED_FUNC(deepseek_v41_pack_global_cache,
                              flashinfer::deepseek_v41::PackGlobal);
