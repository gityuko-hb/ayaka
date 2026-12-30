"""Dual Chunk Attention (DCA): config parsing, position boundaries, and exact paged execution."""

from __future__ import annotations

import itertools
from typing import Any

import pytest

from ayaka.configs.model import DualChunkAttentionConfig, ModelConfig
from ayaka.core.errors import ConfigError
from ayaka.core.types import ForwardMode, KVLayoutKind
from ayaka.ops.backend import load_backend
from ayaka.ops.kvcache import RAW_CODEC, KVBuffers
from ayaka.utils.dtypes import DType

torch: Any = pytest.importorskip("torch")

from ayaka.layers.attention.dense import Attention  # noqa: E402
from ayaka.layers.context import ForwardContext  # noqa: E402
from ayaka.layers.dca import (  # noqa: E402
    dca_attention_reference,
    dca_chunk_len,
    dca_domain_slices,
    dca_group_chunk_id,
    dca_key_positions,
    dca_query_positions,
)
from ayaka.layers.rope import RotaryEmbedding  # noqa: E402
from ayaka.models.qwen2 import Qwen2ForCausalLM  # noqa: E402

pytestmark = pytest.mark.unit

QWEN25_1M_JSON: dict[str, object] = {
    "architectures": ["Qwen2ForCausalLM"],
    "vocab_size": 152064,
    "hidden_size": 3584,
    "num_hidden_layers": 28,
    "num_attention_heads": 28,
    "num_key_value_heads": 4,
    "intermediate_size": 18944,
    "max_position_embeddings": 1010000,
    "hidden_act": "silu",
    "rms_norm_eps": 1e-6,
    "tie_word_embeddings": False,
    "rope_theta": 10000000.0,
    "use_sliding_window": False,
    "sliding_window": 131072,
    "dual_chunk_attention_config": {
        "chunk_size": 262144,
        "local_size": 8192,
        "original_max_position_embeddings": 262144,
    },
}


class TestDualChunkAttentionConfig:
    def test_parses_official_qwen25_7b_1m_config(self) -> None:
        cfg = ModelConfig.from_hf_config(QWEN25_1M_JSON)

        assert cfg.max_position_embeddings == 1010000
        assert cfg.context_length == 1010000
        assert cfg.sliding_window is None
        assert cfg.rope_theta == 10000000.0
        assert cfg.dual_chunk_attention == DualChunkAttentionConfig(
            chunk_size=262144,
            local_size=8192,
            original_max_position_embeddings=262144,
        )
        assert cfg.dual_chunk_attention is not None
        assert cfg.dual_chunk_attention.chunk_len == 253952

    def test_rejects_unknown_dca_keys(self) -> None:
        raw = {
            **QWEN25_1M_JSON,
            "dual_chunk_attention_config": {
                "chunk_size": 262144,
                "local_size": 8192,
                "sparse_attention_enabled": True,
            },
        }
        with pytest.raises(ConfigError) as caught:
            ModelConfig.from_hf_config(raw)
        assert caught.value.code == "DCA_UNSUPPORTED"

    def test_rejects_local_size_not_smaller_than_chunk_size(self) -> None:
        with pytest.raises(ConfigError) as caught:
            DualChunkAttentionConfig(chunk_size=128, local_size=128)
        assert caught.value.code == "INVALID_RANGE"

    def test_rejects_dca_without_rope_theta(self) -> None:
        with pytest.raises(ConfigError) as caught:
            ModelConfig(
                architecture="GPT2LMHeadModel",
                vocab_size=64,
                hidden_size=32,
                num_layers=2,
                num_attention_heads=4,
                num_kv_heads=2,
                head_dim=8,
                intermediate_size=64,
                max_position_embeddings=1024,
                hidden_act="gelu_new",
                norm_eps=1e-5,
                tie_word_embeddings=True,
                dual_chunk_attention=DualChunkAttentionConfig(chunk_size=128, local_size=32),
            )
        assert caught.value.code == "DCA_WITHOUT_ROPE"


class TestDcaPositionBoundaries:
    def test_qwen25_1m_critical_boundaries_and_group_alignment(self) -> None:
        cfg = DualChunkAttentionConfig(
            chunk_size=262144, local_size=8192, original_max_position_embeddings=262144
        )
        chunk_len = dca_chunk_len(cfg)
        assert chunk_len == 253952
        # Every DCA chunk boundary is an exact multiple of 128-token SealKV Tiered groups.
        assert chunk_len % 128 == 0
        assert cfg.local_size % 128 == 0
        assert cfg.chunk_size % 128 == 0

        # Check boundaries: 253,952 and 262,144, multiples, +-1, +-16, 1M, and 1,009,999.
        probes: list[int] = []
        for base in (253952, 262144, 507904, 524288, 761856, 1000000):
            for delta in (-16, -1, 0, 1, 16):
                p = base + delta
                if 0 <= p < 1010000:
                    probes.append(p)
        probes.append(1009999)

        pos_t = torch.tensor(probes, dtype=torch.int64)
        k_pos = dca_key_positions(pos_t, cfg)
        q_intra, q_succ, q_inter = dca_query_positions(pos_t, cfg)
        assert int(k_pos.min().item()) >= 0
        assert int(k_pos.max().item()) < chunk_len
        for q_t in (q_intra, q_succ, q_inter):
            assert int(q_t.min().item()) >= 0
            assert int(q_t.max().item()) < cfg.chunk_size

        # For every probe position, verify domain slices partition [0, p+1) cleanly,
        # every relative distance is in [0, chunk_size - 1], and local window < 8192 is exact.
        for p in probes:
            slices = dca_domain_slices(p, p + 1, cfg)
            assert slices[0].start == 0
            assert slices[-1].stop == p + 1
            for a, b in itertools.pairwise(slices):
                assert a.stop == b.start
            # Sample start, end, and local boundary keys in every slice
            for sl in slices:
                sample_keys = {sl.start, sl.stop - 1}
                if sl.start <= p - cfg.local_size + 1 < sl.stop:
                    sample_keys.add(p - cfg.local_size + 1)
                for j in sample_keys:
                    rel = sl.q_pos - (j % chunk_len)
                    assert 0 <= rel < cfg.chunk_size, f"p={p}, j={j}, sl={sl}, rel={rel}"
                    if p - j < cfg.local_size or p < cfg.chunk_size:
                        assert rel == p - j, (
                            f"expected exact rel={p - j} at p={p}, j={j}, got {rel}"
                        )

    def test_group_chunk_id_rejects_cross_boundary_span(self) -> None:
        cfg = DualChunkAttentionConfig(chunk_size=128, local_size=32)  # chunk_len = 96
        assert dca_group_chunk_id(0, 96, cfg) == 0
        assert dca_group_chunk_id(96, 192, cfg) == 1
        with pytest.raises(ValueError, match="crosses DCA chunk boundary"):
            dca_group_chunk_id(80, 112, cfg)


class TestDcaExactEquivalenceAndPagedExecution:
    def test_matches_standard_rope_exactly_below_chunk_size(self) -> None:
        """For 0 <= j <= i < chunk_size (including across chunk_len!), DCA == standard RoPE."""
        ops = load_backend(["torch"], device="cpu", dtype=DType.FP32)
        cfg = DualChunkAttentionConfig(chunk_size=64, local_size=16)  # chunk_len = 48
        seq_len = 64  # crosses chunk_len=48 up to chunk_size-1=63!
        heads, kv_heads, head_dim = 4, 2, 16
        rotary = RotaryEmbedding(head_dim, max_positions=seq_len, theta=10000.0, ops=ops)

        gen = torch.Generator().manual_seed(42)
        q_raw = torch.randn(seq_len, heads, head_dim, generator=gen)
        k_raw = torch.randn(seq_len, kv_heads, head_dim, generator=gen)
        v_raw = torch.randn(seq_len, kv_heads, head_dim, generator=gen)
        pos = torch.arange(seq_len, dtype=torch.int64)

        # Standard RoPE causal attention
        q_std = q_raw.clone()
        k_std = k_raw.clone()
        rotary(pos, q_std, k_std)
        std_out = (
            torch.nn.functional.scaled_dot_product_attention(
                q_std.transpose(0, 1).unsqueeze(0),
                k_std.transpose(0, 1).unsqueeze(0),
                v_raw.transpose(0, 1).unsqueeze(0),
                is_causal=True,
                scale=head_dim**-0.5,
                enable_gqa=True,
            )
            .squeeze(0)
            .transpose(0, 1)
        )

        # DCA attention
        k_dca = rotary.rotate_tensor(dca_key_positions(pos, cfg), k_raw)
        qi_p, qs_p, qx_p = dca_query_positions(pos, cfg)
        dca_out = dca_attention_reference(
            rotary.rotate_tensor(qi_p, q_raw),
            rotary.rotate_tensor(qs_p, q_raw),
            rotary.rotate_tensor(qx_p, q_raw),
            k_dca,
            v_raw,
            pos,
            cfg,
            scale=head_dim**-0.5,
        )

        torch.testing.assert_close(dca_out, std_out, rtol=1e-5, atol=1e-5)

    @pytest.mark.parametrize("layout", [KVLayoutKind.NHD, KVLayoutKind.HND], ids=["nhd", "hnd"])
    def test_paged_attention_layer_matches_dca_reference_across_3_chunks(
        self, layout: KVLayoutKind
    ) -> None:
        """Multi-chunk sequence (2.5 chunks, crossing inter/succ/intra) matches reference."""
        ops = load_backend(["torch"], device="cpu", dtype=DType.FP32)
        cfg = DualChunkAttentionConfig(
            chunk_size=48, local_size=16, original_max_position_embeddings=48
        )  # chunk_len = 32
        block_size = 8
        head_dim = 16
        heads, kv_heads, hidden = 4, 2, 32
        seq_len = 80  # spans chunks 0 [0,32), 1 [32,64), 2 [64,80) -> all 3 domains active!

        rotary = RotaryEmbedding(head_dim, max_positions=cfg.chunk_size, theta=10000.0, ops=ops)
        layer = Attention(
            hidden,
            heads,
            kv_heads,
            head_dim,
            layer_id=0,
            bias=True,
            out_bias=False,
            rotary=rotary,
            dca=cfg,
            ops=ops,
            dtype=torch.float32,
        )
        gen = torch.Generator().manual_seed(17)
        for p in layer.parameters():
            p.copy_(torch.randn(p.shape, generator=gen) * 0.25)

        hidden_seq = torch.randn(seq_len, hidden, generator=gen)
        num_blks = seq_len // block_size
        table = [10, 3, 7, 1, 9, 2, 8, 4, 6, 5]  # scrambled physical blocks
        shape = (
            (num_blks + 2, block_size, kv_heads, head_dim)
            if layout is KVLayoutKind.NHD
            else (num_blks + 2, kv_heads, block_size, head_dim)
        )
        buffers = KVBuffers(
            torch.full(shape, float("nan")),
            torch.full(shape, float("nan")),
            layout,
            RAW_CODEC,
        )

        # Feed in mixed chunks: [0..40), [40..72), [72..79), decode [79]
        chunks = [(0, 40), (40, 32), (72, 7), (79, 1)]
        outs: list[Any] = []
        for first, count in chunks:
            meta = ops.attention.plan(
                ForwardMode.PREFILL if count > 1 else ForwardMode.DECODE,
                torch.tensor([count], dtype=torch.int32),
                torch.tensor([first + count], dtype=torch.int32),
                torch.tensor([table], dtype=torch.int32),
                block_size,
            )
            ctx = ForwardContext(attention=meta, kv_buffers={0: buffers})
            outs.append(layer(hidden_seq[first : first + count], ctx))
        paged_out = torch.cat(outs, dim=0)

        # Contiguous reference
        qkv = layer.qkv_proj(hidden_seq)
        q_w, kv_w = heads * head_dim, kv_heads * head_dim
        q = qkv[..., :q_w].reshape(seq_len, heads, head_dim)
        k = qkv[..., q_w : q_w + kv_w].reshape(seq_len, kv_heads, head_dim)
        v = qkv[..., q_w + kv_w :].reshape(seq_len, kv_heads, head_dim)
        pos = torch.arange(seq_len, dtype=torch.int64)
        qi_p, qs_p, qx_p = dca_query_positions(pos, cfg)
        ref_att = dca_attention_reference(
            rotary.rotate_tensor(qi_p, q),
            rotary.rotate_tensor(qs_p, q),
            rotary.rotate_tensor(qx_p, q),
            rotary.rotate_tensor(dca_key_positions(pos, cfg), k),
            v,
            pos,
            cfg,
            scale=layer.scale,
        )
        ref_out = layer.o_proj(ref_att.reshape(seq_len, q_w))

        torch.testing.assert_close(paged_out, ref_out, rtol=1e-5, atol=1e-5)

    def test_qwen2_model_sizes_rotary_table_to_dca_chunk_size(self) -> None:
        ops = load_backend(["torch"], device="cpu", dtype=DType.FP32)
        cfg = ModelConfig(
            architecture="Qwen2ForCausalLM",
            vocab_size=64,
            hidden_size=32,
            num_layers=2,
            num_attention_heads=4,
            num_kv_heads=2,
            head_dim=8,
            intermediate_size=64,
            max_position_embeddings=1010000,
            hidden_act="silu",
            norm_eps=1e-6,
            tie_word_embeddings=False,
            rope_theta=10000000.0,
            dual_chunk_attention=DualChunkAttentionConfig(
                chunk_size=128, local_size=32, original_max_position_embeddings=128
            ),
        )
        model = Qwen2ForCausalLM(cfg, ops=ops, dtype=DType.FP32, device="cpu")
        assert model.rotary.max_positions == 128
        assert model.rotary.cache.shape == (128, 8)
        assert model.decoder_blocks()[0].attn.dca == cfg.dual_chunk_attention


def test_length_scaling_and_tiled_gqa_match_explicit_softmax() -> None:
    cfg = DualChunkAttentionConfig(
        chunk_size=96, local_size=32, original_max_position_embeddings=96
    )
    gen = torch.Generator().manual_seed(27)
    k, v = torch.randn(2, 1041, 2, 8, generator=gen)
    qi, qs, qx = torch.randn(3, 3, 6, 8, generator=gen)
    pos = torch.tensor([95, 1024, 1040])
    sinks = torch.randn(6, generator=gen)
    got = dca_attention_reference(qi, qs, qx, k, v, pos, cfg, scale=0.25, sinks=sinks)
    for r, p in enumerate(pos.tolist()):
        domains = dca_domain_slices(p, k.shape[0], cfg)
        logits = []
        for domain in domains:
            query = {"intra": qi, "succ": qs, "inter": qx}[domain.kind][r]
            keys = k[domain.start : domain.stop].repeat_interleave(3, 1)
            logits.append(torch.einsum("hd,thd->ht", query, keys))
        factor = (1 + 0.1 * torch.tensor((p + 1) / 96).log().clamp_min(0)) ** 2
        scores = torch.cat(logits, -1) * (0.25 * factor)
        weights = torch.cat([scores, sinks[:, None]], -1).softmax(-1)[:, :-1]
        ref = torch.einsum("ht,thd->hd", weights, v[: p + 1].repeat_interleave(3, 1))
        torch.testing.assert_close(got[r], ref)


@pytest.mark.parametrize("layout", [KVLayoutKind.NHD, KVLayoutKind.HND])
def test_paged_fp8_tiles_restore_key_and_value_scales(layout: KVLayoutKind) -> None:
    from ayaka.ops.attention_tiles import paged_kv_tiles
    from ayaka.ops.kvcache import FP8_E4M3_CODEC

    data = torch.arange(32, dtype=torch.float32).reshape(2, 8, 2, 1).to(torch.float8_e4m3fn)
    physical = data if layout is KVLayoutKind.NHD else data.transpose(1, 2).contiguous()
    buffers = KVBuffers(physical, physical, layout, FP8_E4M3_CODEC, k_scale=2, v_scale=4)
    k, v, pos = next(paged_kv_tiles(buffers, torch.tensor([1, 0]), 11))
    ref = data.float().flip(0).flatten(0, 1)[:11]
    torch.testing.assert_close(k, ref * 2)
    torch.testing.assert_close(v, ref * 4)
    torch.testing.assert_close(pos, torch.arange(11))
