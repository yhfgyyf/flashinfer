# GLM-5.3-FLASH NoPE Sparse MLA on SM120

This custom FlashInfer branch adds the GLM-5.3-FLASH NoPE sparse-MLA path for
NVIDIA RTX PRO 6000 / SM120. Use this branch with
[`yhfgyyf/vllm-GLM-5.3-Flash-sm120`](https://github.com/yhfgyyf/vllm-GLM-5.3-Flash-sm120)
until the FlashInfer changes are upstreamed.

中文说明：这个分支是 GLM-5.3-FLASH 在 RTX PRO 6000 / SM120 上运行 NoPE sparse
MLA 的临时配套分支。上游合并前，vLLM 侧需要搭配这个 FlashInfer 源码分支使用。

## Branch Contents

| Item | Value |
| --- | --- |
| Upstream base | `737c7ddf1ab380065e4f3546a9e428f1ceadd902` (`Support per-token NVFP4 ReLU2 MoE`) |
| Integration commit | `b338a943f16d5374dc1df384cfd9ecb19182dce9` (`Preserve the validated GLM-5.3-Flash NoPE kernels`) |
| TP8/H8 test commit | `def89fa6` (`test(sm120): guard GLM NoPE eight-head dispatch`) |
| Target GPU | NVIDIA RTX PRO 6000 Blackwell, SM120 |
| vLLM pair | `yhfgyyf/vllm-GLM-5.3-Flash-sm120` |
| Distribution | Source branch / GitHub source archive only. No custom FlashInfer wheel is claimed. |

## Supported GLM NoPE Shape

The GLM NoPE dispatch is selected with `kv_scale_format="arbitrary_fp32_nope"`.

| Field | Supported values |
| --- | --- |
| Heads | `8`, `16`, `32`, `64` |
| Sparse top-k | `2176` |
| Page block size | `64` |
| `d_qk` / `d_v` | `512` / `512` |
| Packed KV cache | `528` bytes per token |
| Cache layouts | 2D page bytes, 3D `[num_blocks, page_block_size, 528]`, HND, or NHD with one KV-head axis |

The 528-byte GLM NoPE cache stores 512 bytes of FP8 data plus four inline FP32
scale values. The helper APIs are:

```python
from flashinfer.mla._sparse_mla_sm120_cache import (
    glm_nope_gather_and_dequantize,
    glm_nope_quantize_and_cache,
    sparse_mla_sm120_pack_glm_nope_cache,
)
```

The sparse attention path is available through FlashInfer MLA internals and the
vLLM integration:

```python
from flashinfer.mla._sparse_mla_sm120 import _sparse_mla_sm120_paged_attention
```

## Install from Source

Clone and install this branch from source. Do not install a public FlashInfer
wheel when testing this custom path.

```bash
git clone --recursive --branch glm53-flash-nope-sm120 \
  https://github.com/yhfgyyf/flashinfer.git
cd flashinfer
uv venv --python 3.12 --seed
source .venv/bin/activate
UV_DEFAULT_INDEX=https://mirrors.aliyun.com/pypi/simple \
  uv pip install -r requirements.txt
UV_DEFAULT_INDEX=https://mirrors.aliyun.com/pypi/simple \
  uv pip install --upgrade "setuptools>=77" "packaging>=24"
UV_DEFAULT_INDEX=https://mirrors.aliyun.com/pypi/simple \
  uv pip install --no-build-isolation -e . -v
```

If the repository was cloned without submodules:

```bash
git submodule update --init --recursive
```

For a clean JIT rebuild after switching branches:

```bash
rm -rf ~/.cache/flashinfer
export FLASHINFER_JIT_VERBOSE=1
```

Import check:

```bash
.venv/bin/python - <<'PY'
import flashinfer
from flashinfer.mla._sparse_mla_sm120 import _sparse_mla_sm120_paged_attention
from flashinfer.mla._sparse_mla_sm120_cache import glm_nope_quantize_and_cache

print("flashinfer", flashinfer.__version__)
print(_sparse_mla_sm120_paged_attention.__name__)
print(glm_nope_quantize_and_cache.__name__)
PY
```

## JIT Source Path

FlashInfer builds this path through JIT. Kernel source changes are picked up
when the JIT cache is invalidated or its source hash changes.

The JIT spec is `gen_sparse_mla_sm120_module()` in `flashinfer/jit/mla.py`.
It builds the module named `sparse_mla_sm120_glm_nope` from:

- `csrc/sparse_mla_sm120.cu`
- `csrc/sparse_mla_sm120_decode_dsv3_2.cu`
- `csrc/sparse_mla_sm120_decode_dsv4.cu`
- `csrc/sparse_mla_sm120_prefill.cu`
- `csrc/sparse_mla_sm120_cache.cu`
- `csrc/sparse_mla_sm120_jit_binding.cu`

## Validation

Targeted GLM NoPE SM120 tests:

```bash
.venv/bin/python -m pytest \
  tests/attention/test_sparse_mla_sm120.py::test_sparse_mla_sm120_public_api_glm_nope_pbs64_topk2176 \
  tests/attention/test_sparse_mla_sm120.py::test_sparse_mla_sm120_prefill_glm_nope_pbs64_topk2176 \
  -q
```

Recorded result on the validation machine:

```text
4 passed, 2 warnings in 29.01s
```

The parametrized cases cover H8 and H16 for:

- `test_sparse_mla_sm120_public_api_glm_nope_pbs64_topk2176`
- `test_sparse_mla_sm120_prefill_glm_nope_pbs64_topk2176`

Validation environment:

- Python `3.12.14`
- PyTorch `2.13.0+cu130`, CUDA `13.0`
- Triton `3.7.1`
- FlashInfer source branch reporting `flashinfer-python 0.6.18` with
  `flashinfer-cubin 0.6.17`
- `FLASHINFER_DISABLE_VERSION_CHECK=1`
- vLLM `0.27.2rc1.dev53906+precompiled`
- GPU: NVIDIA RTX PRO 6000 Blackwell, SM120

End-to-end TP8 validation was not run because the available host has 4 GPUs.

## vLLM Pairing

Install this FlashInfer branch first, then install or run the matching vLLM
repository:

```bash
git clone https://github.com/yhfgyyf/vllm-GLM-5.3-Flash-sm120.git
cd vllm-GLM-5.3-Flash-sm120
VLLM_USE_PRECOMPILED=1 uv pip install -e . --torch-backend=auto
```

The vLLM repo owns model-side dispatch and serving behavior. This FlashInfer
branch owns the SM120 sparse-MLA kernels, GLM NoPE 528B cache pack/gather
helpers, and JIT bindings.

## Limitations

- This is a custom branch, not an upstream FlashInfer release.
- Use source checkout or GitHub source archives; no custom wheel is published
  here.
- The dedicated GLM NoPE top-k 2176 dispatch is documented for heads
  `8/16/32/64`; the recorded targeted test run covers heads `8/16`.
- TP8 end-to-end serving remains unverified on the available 4-GPU host.
- The branch should be replaced with upstream FlashInfer once equivalent SM120
  GLM NoPE sparse-MLA support lands upstream.

## Release Packaging Notes

For GitHub Releases, attach the automatically generated source archives for the
branch/tag and include this README in the release notes. Recommended release
summary:

```text
FlashInfer GLM-5.3-FLASH NoPE sparse MLA for SM120 / RTX PRO 6000.

- Based on upstream 737c7ddf.
- Integration commit: b338a943.
- Supports GLM NoPE heads 8/16/32/64, top-k 2176, page block size 64,
  d_qk=d_v=512, 528B/token packed KV.
- Validated targeted H8/H16 tests: 4 passed, 2 warnings in 29.01s.
- Source branch only; no custom wheel.
- Pair with yhfgyyf/vllm-GLM-5.3-Flash-sm120.
- TP8 end-to-end validation was not run on the 4-GPU host.
```
