"""GPU parity, edge-case, and CUDA Graph tests for M1 fused decode kernels.

Covers:
- ``ayaka_gdn_decode_fused`` (single-kernel fused Gated DeltaNet decode vs unfused 7-kernel path)
- ``ayaka_post_combine_rmsnorm`` (single-pass fused MoE/MLP residual + gated shared + RMSNorm)
- End-to-end ``GatedDeltaNetAttention`` and ``Qwen35Block`` / ``Qwen3_5ForConditionalGeneration``
  parity with and without CUDA Graph capture.
"""

from __future__ import annotations

from typing import Any

import pytest

torch: Any = pytest.importorskip("torch")

from ayaka.configs.model import ModelConfig  # noqa: E402
from ayaka.layers.attention.linear import GatedDeltaNetAttention  # noqa: E402
from ayaka.layers.context import ForwardContext  # noqa: E402
from ayaka.models.qwen3_5 import Qwen3_5ForConditionalGeneration  # noqa: E402
from ayaka.ops.backend import load_backend  # noqa: E402
from ayaka.ops.backends.cuda import kernels  # noqa: E402
from ayaka.ops.linear_attention import LinearAttentionMetadata, RecurrentStateBuffers  # noqa: E402
from ayaka.utils.dtypes import DType  # noqa: E402


def _gdn_ref_decode(
    mixed_raw: Any,
    z: Any,
    a: Any,
    b: Any,
    a_log: Any,
    dt_bias: Any,
    conv1d_weight: Any,
    conv1d_bias: Any | None,
    norm_weight: Any,
    conv_state: Any,
    ssm_state: Any,
    state_slots: Any,
    *,
    num_k_heads: int,
    num_v_heads: int,
    key_head_dim: int,
    value_head_dim: int,
    conv_kernel_size: int,
    scale: float,
    norm_eps: float,
    use_qk_l2norm: bool,
) -> Any:
    """Exact PyTorch reference matching unfused GatedDeltaNetAttention decode step."""
    batch = int(mixed_raw.shape[0])
    key_dim = num_k_heads * key_head_dim
    group = num_v_heads // num_k_heads
    w2 = conv1d_weight.reshape(-1, conv_kernel_size)
    out = torch.zeros(
        (batch, num_v_heads, value_head_dim), dtype=mixed_raw.dtype, device=mixed_raw.device
    )

    for row in range(batch):
        slot = int(state_slots[row].item())
        if slot <= 0:
            continue
        prev = conv_state[slot]
        shifted = torch.cat(
            [prev[:, 1:], mixed_raw[row].to(conv_state.dtype).unsqueeze(-1)], dim=-1
        )
        conv_state[slot].copy_(shifted)
        acc = (shifted.float() * w2.float()).sum(dim=-1)
        if conv1d_bias is not None:
            acc = acc + conv1d_bias.float()
        conv_out = torch.nn.functional.silu(acc).to(mixed_raw.dtype)

        q = conv_out[:key_dim].reshape(num_k_heads, key_head_dim).float()
        k = conv_out[key_dim : 2 * key_dim].reshape(num_k_heads, key_head_dim).float()
        v = conv_out[2 * key_dim :].reshape(num_v_heads, value_head_dim).float()
        if use_qk_l2norm:
            q = q * torch.rsqrt((q * q).sum(dim=-1, keepdim=True) + 1e-6)
            k = k * torch.rsqrt((k * k).sum(dim=-1, keepdim=True) + 1e-6)
        q = q * scale

        g = -a_log.float().exp() * torch.nn.functional.softplus(a[row].float() + dt_bias.float())
        beta = torch.sigmoid(b[row].float())

        y = torch.empty(
            (num_v_heads, value_head_dim), dtype=mixed_raw.dtype, device=mixed_raw.device
        )
        for hv in range(num_v_heads):
            hk = hv // group
            decayed = ssm_state[slot, hv] * torch.exp(g[hv])
            kv_mem = (decayed * k[hk].unsqueeze(-1)).sum(dim=0)
            delta = (v[hv] - kv_mem) * beta[hv]
            updated = decayed + k[hk].unsqueeze(-1) * delta.unsqueeze(0)
            ssm_state[slot, hv].copy_(updated)
            y[hv] = (updated * q[hk].unsqueeze(-1)).sum(dim=0).to(mixed_raw.dtype)

        yf = y.float()
        inv_rms = torch.rsqrt(yf.pow(2).mean(dim=-1, keepdim=True) + norm_eps)
        normed = (yf * inv_rms).to(mixed_raw.dtype)
        gated = (norm_weight * normed) * torch.nn.functional.silu(z[row].float())
        out[row] = gated.to(mixed_raw.dtype)
    return out


@pytest.mark.gpu
@pytest.mark.parametrize(
    ("num_k_heads", "num_v_heads", "key_head_dim", "value_head_dim", "conv_k"),
    [
        (16, 32, 128, 128, 4),  # Qwen3.5-35B-A3B exact fast vec4 path (group=2)
        (16, 16, 128, 128, 4),  # Qwen3.5-2B exact fast vec4 path (group=1)
        (4, 8, 64, 64, 4),  # DV=64 fast vec4 path
        (2, 4, 48, 36, 3),  # Generic portable fallback (non-power-of-two dims)
    ],
)
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16, torch.float32])
def test_gdn_decode_fused_matches_reference_and_padding_slot(
    num_k_heads: int,
    num_v_heads: int,
    key_head_dim: int,
    value_head_dim: int,
    conv_k: int,
    dtype: Any,
) -> None:
    assert kernels.has_gdn_decode_fused()
    gen = torch.Generator("cuda").manual_seed(17 + num_v_heads + value_head_dim)
    batch = 4
    num_slots = 6
    conv_dim = 2 * num_k_heads * key_head_dim + num_v_heads * value_head_dim

    mixed_raw = torch.randn((batch, conv_dim), generator=gen, device="cuda").to(dtype) * 0.3
    z = (
        torch.randn((batch, num_v_heads, value_head_dim), generator=gen, device="cuda").to(dtype)
        * 0.3
    )
    a = torch.randn((batch, num_v_heads), generator=gen, device="cuda").to(dtype) * 0.3
    b = torch.randn((batch, num_v_heads), generator=gen, device="cuda").to(dtype) * 0.3
    a_log = torch.randn((num_v_heads,), generator=gen, device="cuda").float() * 0.2
    dt_bias = torch.randn((num_v_heads,), generator=gen, device="cuda").float() * 0.2
    conv1d_weight = (
        torch.randn((conv_dim, 1, conv_k), generator=gen, device="cuda").to(dtype) * 0.25
    )
    norm_weight = (torch.randn((value_head_dim,), generator=gen, device="cuda") * 0.2 + 1.0).to(
        dtype
    )

    conv_state_ref = (
        torch.randn((num_slots, conv_dim, conv_k), generator=gen, device="cuda").to(dtype) * 0.2
    )
    ssm_state_ref = (
        torch.randn(
            (num_slots, num_v_heads, key_head_dim, value_head_dim), generator=gen, device="cuda"
        ).float()
        * 0.1
    )
    conv_state_fused = conv_state_ref.clone()
    ssm_state_fused = ssm_state_ref.clone()

    # Include padding slot 0 alongside active slots (tests zero output + zero state mutation).
    state_slots = torch.tensor([3, 0, 5, 0], dtype=torch.int32, device="cuda")
    pad_conv_before = conv_state_fused[0].clone()
    pad_ssm_before = ssm_state_fused[0].clone()

    scale = key_head_dim**-0.5
    ref_out = _gdn_ref_decode(
        mixed_raw,
        z,
        a,
        b,
        a_log,
        dt_bias,
        conv1d_weight,
        None,
        norm_weight,
        conv_state_ref,
        ssm_state_ref,
        state_slots,
        num_k_heads=num_k_heads,
        num_v_heads=num_v_heads,
        key_head_dim=key_head_dim,
        value_head_dim=value_head_dim,
        conv_kernel_size=conv_k,
        scale=scale,
        norm_eps=1e-6,
        use_qk_l2norm=True,
    )
    fused_out = torch.full_like(ref_out, 7.0)
    ok = kernels.gdn_decode_fused(
        mixed_raw,
        z,
        a,
        b,
        a_log,
        dt_bias,
        conv1d_weight,
        None,
        norm_weight,
        conv_state_fused,
        ssm_state_fused,
        state_slots,
        fused_out,
        num_k_heads=num_k_heads,
        num_v_heads=num_v_heads,
        key_head_dim=key_head_dim,
        value_head_dim=value_head_dim,
        conv_kernel_size=conv_k,
        scale=scale,
        norm_eps=1e-6,
        use_qk_l2norm=True,
    )
    assert ok

    atol = 2e-2 if dtype == torch.bfloat16 else (5e-3 if dtype == torch.float16 else 1e-4)
    rtol = 2e-2 if dtype == torch.bfloat16 else (5e-3 if dtype == torch.float16 else 1e-4)
    assert torch.allclose(fused_out, ref_out, atol=atol, rtol=rtol)
    assert torch.equal(conv_state_fused, conv_state_ref)
    assert torch.allclose(ssm_state_fused, ssm_state_ref, atol=1e-4, rtol=1e-4)
    # Padding rows output exact zeros and never touch slot 0 state.
    assert torch.equal(fused_out[1], torch.zeros_like(fused_out[1]))
    assert torch.equal(fused_out[3], torch.zeros_like(fused_out[3]))
    assert torch.equal(conv_state_fused[0], pad_conv_before)
    assert torch.equal(ssm_state_fused[0], pad_ssm_before)


@pytest.mark.gpu
def test_gdn_decode_fused_layer_cuda_graph_parity(monkeypatch: pytest.MonkeyPatch) -> None:
    """GatedDeltaNetAttention fused path inside CUDA Graph matches unfused multi-step decode."""
    ops = load_backend(("torch",), device="cuda", dtype=DType.BF16)
    attn = GatedDeltaNetAttention(
        hidden_size=256,
        num_k_heads=4,
        num_v_heads=8,
        key_head_dim=64,
        value_head_dim=64,
        conv_kernel_size=4,
        layer_id=0,
        use_qk_l2norm=True,
        norm_eps=1e-6,
        ops=ops,
        dtype=torch.bfloat16,
        device="cuda",
    )
    gen = torch.Generator("cuda").manual_seed(99)
    with torch.no_grad():
        for name, p in attn.named_parameters():
            if "norm_weight" in name:
                p.copy_(torch.ones_like(p))
            else:
                p.copy_(torch.randn(p.shape, generator=gen, device="cuda").to(p.dtype) * 0.08)

    conv_dim = attn.conv_dim
    conv0 = torch.randn((3, conv_dim, 4), generator=gen, device="cuda").bfloat16() * 0.1
    ssm0 = torch.randn((3, 8, 64, 64), generator=gen, device="cuda").float() * 0.1
    steps = [torch.randn((2, 256), generator=gen, device="cuda").bfloat16() * 0.2 for _ in range(5)]
    slots = torch.tensor([1, 2], dtype=torch.int32, device="cuda")
    cu = torch.tensor([0, 1, 2], dtype=torch.int32, device="cuda")
    meta = LinearAttentionMetadata(
        state_slots=slots,
        cu_seqlens=cu,
        rows_per_request=torch.tensor([1, 1], dtype=torch.int32, device="cuda"),
        is_prefill=False,
    )

    # Unfused reference run (force has_gdn_decode_fused -> False)
    st_ref = RecurrentStateBuffers(conv_state=conv0.clone(), ssm_state=ssm0.clone())
    dummy_attn: Any = None
    ctx_ref = ForwardContext(
        attention=dummy_attn,
        kv_buffers={},
        linear_attention=meta,
        state_buffers={0: st_ref},
    )
    ref_outs: list[Any] = []
    with monkeypatch.context() as m:
        m.setattr(kernels, "has_gdn_decode_fused", lambda: False)
        for x in steps:
            ref_outs.append(attn(x, ctx_ref).clone())

    # Fused CUDA Graph replay run
    st_fused = RecurrentStateBuffers(conv_state=conv0.clone(), ssm_state=ssm0.clone())
    ctx_fused = ForwardContext(
        attention=dummy_attn,
        kv_buffers={},
        linear_attention=meta,
        state_buffers={0: st_fused},
    )
    x_buf = steps[0].clone()
    out_buf = torch.empty_like(x_buf)

    # Warmup on throwaway state so live state starts identically at step 0.
    st_warm = RecurrentStateBuffers(conv_state=conv0.clone(), ssm_state=ssm0.clone())
    attn(
        x_buf,
        ForwardContext(
            attention=dummy_attn,
            kv_buffers={},
            linear_attention=meta,
            state_buffers={0: st_warm},
        ),
    )
    torch.cuda.synchronize()

    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        out_buf.copy_(attn(x_buf, ctx_fused))
    # Reset live state after capture (capture does not execute kernels, so st_fused is untouched).
    st_fused.conv_state.copy_(conv0)
    st_fused.ssm_state.copy_(ssm0)

    for idx, x in enumerate(steps):
        x_buf.copy_(x)
        graph.replay()
        assert torch.allclose(out_buf, ref_outs[idx], atol=2e-2, rtol=2e-2)
    assert torch.allclose(st_fused.ssm_state, st_ref.ssm_state, atol=2e-4, rtol=2e-4)


@pytest.mark.gpu
@pytest.mark.parametrize("hidden_size", [256, 2048, 3584, 5120, 300])
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16, torch.float32])
@pytest.mark.parametrize("with_shared", [True, False])
@pytest.mark.parametrize("unit_offset", [True, False])
def test_post_combine_rmsnorm_matches_reference(
    hidden_size: int,
    dtype: Any,
    with_shared: bool,
    unit_offset: bool,
) -> None:
    assert kernels.has_post_combine_rmsnorm()
    gen = torch.Generator("cuda").manual_seed(42 + hidden_size)
    rows = 4
    moe = torch.randn((rows, hidden_size), generator=gen, device="cuda").to(dtype) * 0.4
    shared = (
        torch.randn((rows, hidden_size), generator=gen, device="cuda").to(dtype) * 0.4
        if with_shared
        else None
    )
    gate = torch.randn((rows, 1), generator=gen, device="cuda").to(dtype) if with_shared else None
    residual_ref = torch.randn((rows, hidden_size), generator=gen, device="cuda").to(dtype) * 0.5
    residual_fused = residual_ref.clone()
    weight = torch.randn((hidden_size,), generator=gen, device="cuda").to(dtype) * 0.2
    eps = 1e-6
    offset = 1.0 if unit_offset else 0.0

    # Reference
    mlp = moe + (torch.sigmoid(gate) * shared) if with_shared else moe
    residual_ref = (residual_ref + mlp).to(dtype)
    rf = residual_ref.float()
    inv_rms = torch.rsqrt(rf.pow(2).mean(dim=-1, keepdim=True) + eps)
    out_ref = (rf * inv_rms * (weight.float() + offset)).to(dtype)

    # Fused (also exercise in-place aliasing out_normed == moe_out!)
    moe_alias = moe.clone()
    ok = kernels.post_combine_rmsnorm(
        moe_alias,
        shared,
        gate,
        residual_fused,
        weight,
        moe_alias,
        eps=eps,
        weight_offset=offset,
    )
    assert ok
    atol = 2e-2 if dtype == torch.bfloat16 else (4e-3 if dtype == torch.float16 else 1e-5)
    assert torch.allclose(residual_fused, residual_ref, atol=atol, rtol=1e-2)
    assert torch.allclose(moe_alias, out_ref, atol=atol, rtol=1e-2)


@pytest.mark.gpu
def test_qwen35_moe_forward_post_combine_parity(monkeypatch: pytest.MonkeyPatch) -> None:
    """Full Qwen3_5ForConditionalGeneration (GDN + Sparse MoE) matches unfused path."""
    cfg = ModelConfig(
        architecture="Qwen3_5MoeForConditionalGeneration",
        vocab_size=256,
        hidden_size=256,
        intermediate_size=512,
        num_layers=2,
        num_attention_heads=4,
        num_kv_heads=2,
        head_dim=64,
        max_position_embeddings=128,
        hidden_act="silu",
        rope_theta=10000.0,
        norm_eps=1e-6,
        layer_types=("linear_attention", "linear_attention"),
        linear_num_key_heads=4,
        linear_num_value_heads=8,
        linear_key_head_dim=64,
        linear_value_head_dim=64,
        linear_conv_kernel_dim=4,
        num_experts=4,
        experts_per_token=2,
        moe_intermediate_size=128,
        shared_expert_intermediate_size=128,
        tie_word_embeddings=True,
    )
    ops = load_backend(("torch",), device="cuda", dtype=DType.BF16)
    model = Qwen3_5ForConditionalGeneration(cfg, ops=ops, dtype=DType.BF16, device="cuda")
    gen = torch.Generator("cuda").manual_seed(7)
    with torch.no_grad():
        for name, p in model.named_parameters():
            if "norm.weight" in name or "layernorm.weight" in name:
                p.zero_()
            elif "norm_weight" in name:
                p.fill_(1.0)
            else:
                p.copy_(torch.randn(p.shape, generator=gen, device="cuda").to(p.dtype) * 0.05)

    state_group = model.state_spec()
    assert state_group is not None
    spec = state_group.spec
    conv_init = {
        lid: torch.randn(
            (3, spec.conv_dim, spec.conv_kernel_size), generator=gen, device="cuda"
        ).bfloat16()
        * 0.05
        for lid in (0, 1)
    }
    ssm_init = {
        lid: torch.randn(
            (3, spec.num_v_heads, spec.key_head_dim, spec.value_head_dim),
            generator=gen,
            device="cuda",
        ).float()
        * 0.05
        for lid in (0, 1)
    }
    tokens = torch.tensor([5, 19], dtype=torch.int64, device="cuda")
    meta = LinearAttentionMetadata(
        state_slots=torch.tensor([1, 2], dtype=torch.int32, device="cuda"),
        cu_seqlens=torch.tensor([0, 1, 2], dtype=torch.int32, device="cuda"),
        rows_per_request=torch.tensor([1, 1], dtype=torch.int32, device="cuda"),
        is_prefill=False,
    )

    states_ref = {
        lid: RecurrentStateBuffers(
            conv_state=conv_init[lid].clone(), ssm_state=ssm_init[lid].clone()
        )
        for lid in (0, 1)
    }
    dummy_attn: Any = None
    with monkeypatch.context() as m:
        m.setattr(kernels, "has_gdn_decode_fused", lambda: False)
        m.setattr(kernels, "has_post_combine_rmsnorm", lambda: False)
        h_ref = model(
            tokens,
            ForwardContext(
                attention=dummy_attn,
                kv_buffers={},
                linear_attention=meta,
                state_buffers=states_ref,
            ),
        )

    states_fused = {
        lid: RecurrentStateBuffers(
            conv_state=conv_init[lid].clone(), ssm_state=ssm_init[lid].clone()
        )
        for lid in (0, 1)
    }
    h_fused = model(
        tokens,
        ForwardContext(
            attention=dummy_attn,
            kv_buffers={},
            linear_attention=meta,
            state_buffers=states_fused,
        ),
    )
    assert torch.allclose(h_fused, h_ref, atol=3e-2, rtol=2e-2)
    # Layer 0 receives identical BF16 input -> ssm_state matches to ~1e-8; layer 1 receives
    # layer 0's post_combine_rmsnorm output (up to 1 BF16 ULP), so ssm_state matches within 1e-3.
    assert torch.allclose(states_fused[0].ssm_state, states_ref[0].ssm_state, atol=1e-5, rtol=1e-5)
    assert torch.allclose(states_fused[1].ssm_state, states_ref[1].ssm_state, atol=1e-3, rtol=1e-3)
