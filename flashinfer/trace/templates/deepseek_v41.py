"""Trace schema for DeepSeek-V4.1 mixed sparse MLA."""

from ..template import Const, Scalar, Tensor, TraceTemplate, Var


deepseek_v41_mixed_sparse_trace = TraceTemplate(
    op_type="mla_mixed_sparse",
    name_prefix="deepseek_v41_mixed_sparse",
    description=(
        "BF16-Q sparse attention over the post-RoPE FP8-group32 sliding-window "
        "cache and the optional FP4-group16 global cache. Cache rows remain packed."
    ),
    axes={
        "num_tokens": Var(),
        "num_heads": Const(abbrev="h"),
        "head_dim": Const(value=512, abbrev="d"),
        "swa_topk": Var(),
        "global_topk": Var(),
    },
    inputs={
        "q": Tensor(["num_tokens", "num_heads", "head_dim"]),
        "swa_cache": Tensor(["swa_storage_bytes"]),
        "global_cache": Tensor(["global_storage_bytes"], optional=True),
        "swa_slots": Tensor(["num_tokens", "swa_topk"]),
        "global_slots": Tensor(["num_tokens", "global_topk"], optional=True),
        "sinks": Tensor(["num_heads"], optional=True),
        "sm_scale": Scalar("float32"),
    },
    outputs={"out": Tensor(["num_tokens", "num_heads", "head_dim"], dtype_from="q")},
    constraints=[
        "num_heads in {8,16,32}",
        "SWA format fp8_e4m3+ue8m0_g32, 528 bytes/row",
        "global format fp4_e2m1+e4m3_g16, 288 bytes/row",
    ],
    tags=["mla", "deepseek-v4.1", "mixed-cache", "tensor-core"],
)
