"""Test the FP8 cache path before and after the first DCA chunk boundary."""

import pytest

torch = pytest.importorskip("torch")
from ayaka.configs.model import DualChunkAttentionConfig  # noqa: E402
from ayaka.core.types import ForwardMode, KVLayoutKind  # noqa: E402
from ayaka.layers.attention.dense import Attention  # noqa: E402
from ayaka.layers.context import ForwardContext  # noqa: E402
from ayaka.layers.rope import RotaryEmbedding  # noqa: E402
from ayaka.ops.backend import load_backend  # noqa: E402
from ayaka.ops.kvcache import FP8_E4M3_CODEC, KVBuffers  # noqa: E402
from ayaka.utils.dtypes import DType  # noqa: E402


@pytest.mark.gpu
def test_fp8_dca_across_chunk_boundary() -> None:
    ops = load_backend(["torch"], device="cuda", dtype=DType.BF16)
    cfg = DualChunkAttentionConfig(chunk_size=12, local_size=4)
    rot = RotaryEmbedding(64, max_positions=12, theta=10000.0, ops=ops, device="cuda")
    layer = Attention(
        128,
        2,
        1,
        64,
        layer_id=0,
        bias=False,
        out_bias=False,
        rotary=rot,
        dca=cfg,
        ops=ops,
        dtype=torch.bfloat16,
        device="cuda",
    )
    shape = (3, 16, 1, 64)
    buf = KVBuffers(
        torch.zeros(shape, dtype=torch.float8_e4m3fn, device="cuda"),
        torch.zeros(shape, dtype=torch.float8_e4m3fn, device="cuda"),
        KVLayoutKind.NHD,
        FP8_E4M3_CODEC,
        k_scale=2,
        v_scale=2,
    )

    def run(n: int) -> None:
        meta = ops.attention.plan(
            ForwardMode.PREFILL,
            torch.tensor([n], dtype=torch.int32, device="cuda"),
            torch.tensor([n], dtype=torch.int32, device="cuda"),
            torch.tensor([[1]], dtype=torch.int32, device="cuda"),
            16,
        )
        ctx = ForwardContext(attention=meta, kv_buffers={0: buf})
        q = torch.zeros((n, 2, 64), device="cuda", dtype=torch.bfloat16)
        k = torch.zeros((n, 1, 64), device="cuda", dtype=torch.bfloat16)
        v = torch.ones_like(k) * 4
        out = layer._forward_dca(q, k, v, ctx)
        torch.testing.assert_close(out, torch.full_like(out, 4))

    for n in (8, 9):
        run(n)
