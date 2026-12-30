"""Inkling 2's vision transformer: one text embedding per 40x40 pixel square of an image.

An image is cut into 20x20 patches. Each image is a sequence of its own, a class token and then its
patches, with full attention between them. The position of a patch enters twice: a learned
32x32 table, interpolated to the image's grid, is added to its embedding, and rotary angles of
its row and column turn the queries and keys. The features of every 2x2 square are then projected
to one text embedding.

Module names are the checkpoint's own (``model.visual.*``).
"""

from __future__ import annotations

from typing import TYPE_CHECKING, cast

import torch
import torch.nn.functional as functional
from torch import nn

from ayaka.core.errors import ModelLoadError
from ayaka.models._vision_common import count_module_tensor_bytes, load_prefixed_weights
from ayaka.multimodal.preprocess import preprocess_inkling2

if TYPE_CHECKING:
    from collections.abc import Sequence
    from pathlib import Path

    from ayaka.configs.model import ModelConfig
    from ayaka.core.multimodal import ImageInput, VisionSpec

__all__ = ["Inkling2VisionTower"]

#: Neither the published config nor its reference implementations make this configurable.
_ROPE_THETA = 10000.0


class _Attention(nn.Module):
    def __init__(self, width: int, heads: int) -> None:
        super().__init__()
        self.heads = heads
        self.q_proj = nn.Linear(width, width)
        self.k_proj = nn.Linear(width, width)
        self.v_proj = nn.Linear(width, width)
        self.out_proj = nn.Linear(width, width)

    def forward(self, x: torch.Tensor, angles: torch.Tensor) -> torch.Tensor:
        """``x`` ``[1 + patches, width]`` of one image."""
        rows = x.shape[0]
        q, k, v = (
            projection(x).view(rows, self.heads, -1).transpose(0, 1)
            for projection in (self.q_proj, self.k_proj, self.v_proj)
        )
        mixed = functional.scaled_dot_product_attention(
            _rotate(q, angles)[None], _rotate(k, angles)[None], v[None]
        )
        return self.out_proj(mixed[0].transpose(0, 1).reshape(rows, -1))


class _Mlp(nn.Module):
    def __init__(self, width: int, inner: int) -> None:
        super().__init__()
        self.c_fc = nn.Linear(width, inner)
        self.c_proj = nn.Linear(inner, width)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.c_proj(functional.gelu(self.c_fc(x)))


class _LayerScale(nn.Module):
    def __init__(self, width: int) -> None:
        super().__init__()
        self.gamma = nn.Parameter(torch.empty(width))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x * self.gamma


class _Layer(nn.Module):
    def __init__(self, width: int, heads: int, inner: int, eps: float) -> None:
        super().__init__()
        self.ln_1 = nn.LayerNorm(width, eps=eps)
        self.self_attn = _Attention(width, heads)
        self.ls_1 = _LayerScale(width)
        self.ln_2 = nn.LayerNorm(width, eps=eps)
        self.mlp = _Mlp(width, inner)
        self.ls_2 = _LayerScale(width)

    def forward(self, x: torch.Tensor, angles: torch.Tensor) -> torch.Tensor:
        x = x + self.ls_1(self.self_attn(self.ln_1(x), angles))
        return x + self.ls_2(self.mlp(self.ln_2(x)))


class _Embeddings(nn.Module):
    def __init__(self, width: int, patch: int, grid: int) -> None:
        super().__init__()
        self.grid = grid
        self.patch_embedding = nn.Linear(3 * patch * patch, width, bias=False)
        self.position_embedding = nn.Parameter(torch.empty(grid * grid, width))
        self.class_embedding = nn.Parameter(torch.empty(width))
        self.cls_position_embedding = nn.Parameter(torch.empty(width))

    def forward(self, patches: torch.Tensor, rows: int, cols: int) -> torch.Tensor:
        """The class token, then the ``rows * cols`` patches in raster order."""
        table = self.position_embedding.float().view(1, self.grid, self.grid, -1)
        positions = functional.interpolate(
            table.permute(0, 3, 1, 2), size=(rows, cols), mode="bilinear", align_corners=False
        )
        embedded = self.patch_embedding(patches)
        embedded = embedded + positions[0].flatten(1).t().to(embedded.dtype)
        first = self.class_embedding + self.cls_position_embedding
        return torch.cat((first[None], embedded))


class _Backbone(nn.Module):
    def __init__(self, width: int, patch: int, grid: int, layers: nn.ModuleList, eps: float):
        super().__init__()
        self.embeddings = _Embeddings(width, patch, grid)
        self.ln_pre = nn.LayerNorm(width, eps=eps)
        self.layers = layers


class Inkling2VisionTower(nn.Module):
    """The ``model.visual`` weights of an Inkling 2 checkpoint.

    Raises:
        ModelLoadError: If ``vision_config`` is missing, or describes another tower.
    """

    def __init__(
        self,
        config: ModelConfig,
        *,
        dtype: torch.dtype,
        device: torch.device | str | None = None,
    ) -> None:
        super().__init__()
        vision, spec = config.vision_config, config.vision_spec
        if vision is None or spec is None:
            raise ModelLoadError(f"{config.architecture} has no vision_config")

        def number(name: str, default: float | None = None) -> float:
            value = vision.get(name, default)
            if isinstance(value, bool) or not isinstance(value, (int, float)) or value <= 0:
                raise ModelLoadError(f"vision_config.{name} must be a positive number: {value!r}")
            return float(value)

        width, heads = int(number("hidden_size")), int(number("num_attention_heads"))
        eps, inner = number("layer_norm_eps"), int(width * number("mlp_ratio", 4.0))
        out = int(number("text_hidden_size", config.hidden_size))
        if width % heads or (width // heads) % 4 or out != config.hidden_size:
            raise ModelLoadError(
                f"vision_config does not fit the model: width {width}, {heads} heads, output "
                f"{out} for a text width of {config.hidden_size}"
            )
        self.dtype = dtype
        self.width, self.head_dim = width, width // heads
        self.patch, self.merge = spec.patch_size, spec.spatial_merge_size
        bias = bool(vision.get("projector_bias", False))
        projected = int(number("projection_hidden_dim"))
        with torch.device(device or "cpu"):
            layers = nn.ModuleList(
                _Layer(width, heads, inner, eps) for _ in range(int(number("num_hidden_layers")))
            )
            self.backbone = _Backbone(
                width, self.patch, int(number("posemb_grid_size")), layers, eps
            )
            self.proj_in = nn.Linear(self.merge**2 * width, projected, bias=bias)
            self.proj_out = nn.Linear(projected, out, bias=bias)
        self.to(dtype)
        self.requires_grad_(requires_grad=False)

    @property
    def is_loaded(self) -> bool:
        """Whether the weights are on a device, not only described."""
        return self.proj_in.weight.device.type != "meta"

    def weight_bytes(self) -> int:
        """Bytes of the weights in the compute dtype."""
        return count_module_tensor_bytes(self, self.dtype.itemsize)

    def activation_bytes(self, height: int = 768, width: int = 1024) -> int:
        """An estimate of the workspace one image needs: queries, keys, values and the MLP."""
        patches = -(-height // self.patch) * -(-width // self.patch)
        return patches * self.width * self.dtype.itemsize * 12

    def load_from_safetensors(
        self, directory: Path, *, device: torch.device | str | None, dtype: torch.dtype
    ) -> None:
        """Read the ``model.visual.*`` tensors of the checkpoint in ``directory``."""
        load_prefixed_weights(
            self,
            directory,
            prefixes=("model.visual.",),
            strip_prefixes=("model.visual.",),
            device=device,
            dtype=dtype,
        )

    def forward(self, squares: torch.Tensor, rows: int, cols: int) -> torch.Tensor:
        """The text embeddings of one image.

        Args:
            squares: ``[rows * cols, side, side, 3]`` pixels in ``[-1, 1]``, raster order.
            rows: Squares from top to bottom.
            cols: Squares from left to right.
        """
        merge, patch = self.merge, self.patch
        high, wide = rows * merge, cols * merge
        # [rows, merge, patch, cols, merge, patch, 3] is the image again: read its patches.
        image = squares.view(rows, cols, merge * patch, merge * patch, 3).transpose(1, 2)
        patches = image.reshape(high, patch, wide, patch, 3).transpose(1, 2)
        patches = patches.reshape(-1, 3 * patch**2)
        x = self.backbone.ln_pre(self.backbone.embeddings(patches.to(self.dtype), high, wide))
        angles = self._angles(high, wide, x.device)
        for layer in self.backbone.layers:
            x = layer(x, angles)
        grid = x[1:].view(rows, merge, cols, merge, -1).transpose(1, 2)
        merged = grid.reshape(rows * cols, -1)
        return self.proj_out(functional.gelu(self.proj_in(merged)))

    def _angles(self, rows: int, cols: int, device: torch.device) -> torch.Tensor:
        """``[1 + rows * cols, head_dim / 2]``: column angles, then row angles, counted from 1.

        The class token is at row and column 0, so it is not turned.
        """
        half = self.head_dim // 2
        exponent = torch.arange(0, half, 2, device=device, dtype=torch.float32) / half
        frequency = 1.0 / _ROPE_THETA**exponent
        row = torch.arange(1, rows + 1, device=device, dtype=torch.float32)
        col = torch.arange(1, cols + 1, device=device, dtype=torch.float32)
        by_col = (col[:, None] * frequency).repeat(rows, 1)
        by_row = (row[:, None] * frequency).repeat_interleave(cols, dim=0)
        return functional.pad(torch.cat((by_col, by_row), dim=-1), (0, 0, 1, 0))

    @torch.inference_mode()
    def encode_images(
        self, images: Sequence[ImageInput], spec: VisionSpec
    ) -> tuple[torch.Tensor, ...]:
        """One ``[tokens, text width]`` tensor per image."""
        device = self.proj_in.weight.device
        encoded: list[torch.Tensor] = []
        for image in images:
            squares, rows, cols = preprocess_inkling2(image, spec)
            encoded.append(cast("torch.Tensor", self(squares.to(device), rows, cols)))
        return tuple(encoded)


def _rotate(x: torch.Tensor, angles: torch.Tensor) -> torch.Tensor:
    """Turn neighbouring channel pairs of ``[heads, rows, head_dim]`` by ``angles``."""
    pairs = x.float().view(*x.shape[:-1], -1, 2)
    even, odd = pairs[..., 0], pairs[..., 1]
    cos, sin = angles.cos(), angles.sin()
    turned = torch.stack((even * cos - odd * sin, even * sin + odd * cos), dim=-1)
    return turned.flatten(-2).to(x.dtype)
