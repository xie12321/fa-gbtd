"""Qwen3.5-style dynamic-resolution visual tower.

The architecture is adapted from Qwen3.5's vision encoder and the
HuggingFace Transformers vision helpers (Apache-2.0).  It keeps the
Qwen3.5 vision design:

* 16x16 patch embedding with temporal_patch_size=2 (images are repeated),
* learned 2D position grid interpolated bilinearly to each image's (H, W),
* axial 2D vision RoPE,
* variable-length packed attention (cu_seqlens),
* 2x2 spatial merger reducing the number of visual tokens by 4.

There is no fixed image_size.  A raw image may have any H x W; the image
helper resizes it to a multiple of patch_size * spatial_merge_size within
the configured pixel budget, matching Qwen's image processor.

This tower has learned 2D positions and 2D RoPE.  Only the MPG decoder
trunk is required to be NoPE.
"""

from __future__ import annotations

import math
from typing import List, Optional, Sequence, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from .config import QwenVisualConfig


# ---------------------------------------------------------------------------
# Qwen grid helpers (from transformers/vision_utils.py, Apache-2.0)
# ---------------------------------------------------------------------------


def get_vision_cu_seqlens(grid_thw: torch.Tensor) -> torch.Tensor:
    """Cumulative attention segment lengths for packed image grids."""
    seqlens = torch.repeat_interleave(
        grid_thw[:, 1] * grid_thw[:, 2], grid_thw[:, 0]
    )
    return F.pad(seqlens.cumsum(dim=0, dtype=torch.int32), (1, 0), value=0)


def get_vision_position_ids(
    grid_thw: torch.Tensor,
    spatial_merge_size: int,
) -> torch.Tensor:
    """Return (H, W) position ids in Qwen's spatial-merge block order."""
    device = grid_thw.device
    position_ids = []
    for t, h, w in grid_thw.tolist():
        merge = spatial_merge_size
        hpos_ids, wpos_ids = torch.meshgrid(
            torch.arange(h, device=device),
            torch.arange(w, device=device),
            indexing="ij",
        )
        block_shape = (h // merge, merge, w // merge, merge)
        hpos_ids = hpos_ids.reshape(block_shape).transpose(1, 2).flatten()
        wpos_ids = wpos_ids.reshape(block_shape).transpose(1, 2).flatten()
        position_ids.append(
            torch.stack([hpos_ids, wpos_ids], dim=-1).repeat(t, 1)
        )
    return torch.cat(position_ids, dim=0)


def _interpolation_axis_taps_weights(
    index: torch.Tensor,
    size: torch.Tensor,
    side: int,
    align_corners: bool,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Bilinear taps/weights into a ``side``-length source table."""
    index = index.to(torch.float32)
    if align_corners:
        src = index * (side - 1) / torch.clamp(size - 1, min=1)
    else:
        src = (index + 0.5) * side / size - 0.5
    floor = torch.floor(src)
    offsets = torch.arange(0, 2, device=index.device)
    raw_taps = floor.long()[:, None] + offsets
    taps = raw_taps.clamp(0, side - 1)
    distance = (src[:, None] - floor[:, None] - offsets).abs()
    weights = (1 - distance).clamp(min=0)
    return taps, weights


def get_vision_interpolation_indices_and_weights(
    grid_thw: torch.Tensor,
    num_grid_per_side: int,
    spatial_merge_size: int,
    align_corners: bool = True,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Bilinear indices/weights resampling the learned square position grid.

    The returned patch order is ``(block_row, block_col, in_row, in_col)`` when
    ``spatial_merge_size > 1``; this matches Qwen's patchify order and its 2x2
    merger.
    """
    side = num_grid_per_side
    merge = spatial_merge_size
    device = grid_thw.device

    counts = grid_thw[:, 0] * grid_thw[:, 1] * grid_thw[:, 2]
    heights = torch.repeat_interleave(grid_thw[:, 1], counts)
    widths = torch.repeat_interleave(grid_thw[:, 2], counts)
    starts = torch.repeat_interleave(
        F.pad(counts.cumsum(0)[:-1], (1, 0)), counts
    )
    within = (
        torch.arange(counts.sum(), device=device) - starts
    ) % (heights * widths)

    blocks_w = widths // merge
    in_col = within % merge
    in_row = (within // merge) % merge
    block_col = (within // (merge * merge)) % blocks_w
    block_row = within // (merge * merge * blocks_w)
    row = block_row * merge + in_row
    col = block_col * merge + in_col

    h_taps, h_weights = _interpolation_axis_taps_weights(
        row, heights, side, align_corners
    )
    w_taps, w_weights = _interpolation_axis_taps_weights(
        col, widths, side, align_corners
    )
    n = h_taps.shape[1]
    indices = (
        h_taps[:, :, None] * side + w_taps[:, None, :]
    ).reshape(-1, n * n)
    weights = (
        h_weights[:, :, None] * w_weights[:, None, :]
    ).reshape(-1, n * n)
    return indices, weights


# ---------------------------------------------------------------------------
# Image preprocessing helpers
# ---------------------------------------------------------------------------


def smart_resize(
    height: int,
    width: int,
    factor: int = 32,
    min_pixels: int = 65536,
    max_pixels: int = 16777216,
) -> Tuple[int, int]:
    """Resize dimensions to a multiple of ``factor`` within pixel budget."""
    if max(height, width) / min(height, width) > 200:
        raise ValueError(
            "absolute aspect ratio must be below 200, got %.1f"
            % (max(height, width) / min(height, width))
        )
    h_bar = round(height / factor) * factor
    w_bar = round(width / factor) * factor
    if h_bar * w_bar > max_pixels:
        beta = math.sqrt((height * width) / max_pixels)
        h_bar = max(factor, math.floor(height / beta / factor) * factor)
        w_bar = max(factor, math.floor(width / beta / factor) * factor)
    elif h_bar * w_bar < min_pixels:
        beta = math.sqrt(min_pixels / (height * width))
        h_bar = math.ceil(height * beta / factor) * factor
        w_bar = math.ceil(width * beta / factor) * factor
    return h_bar, w_bar


def patchify_images(
    images: Sequence[torch.Tensor],
    patch_size: int,
    temporal_patch_size: int,
    spatial_merge_size: int,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Patchify RGB images into Qwen's flat ``pixel_values`` layout.

    Returns ``pixel_values`` of shape ``[total_patches, C*T*P*P]`` and
    ``grid_thw`` of shape ``[num_images, 3]``.
    """
    merged = []
    grids = []
    for image in images:
        if image.dim() != 3:
            raise ValueError("each image must be [C, H, W]")
        c, h, w = image.shape
        if h % patch_size != 0 or w % patch_size != 0:
            raise ValueError(
                "image H, W must be divisible by patch_size, got %s" % ((h, w),)
            )
        merge = spatial_merge_size
        if h % (patch_size * merge) != 0 or w % (patch_size * merge) != 0:
            raise ValueError(
                "image H, W must be divisible by patch_size*spatial_merge_size"
            )
        g_h = h // patch_size
        g_w = w // patch_size
        # Same reordering as Qwen2VLImageProcessor.patchify.
        patches = image.reshape(
            c, g_h // merge, merge, patch_size,
            g_w // merge, merge, patch_size,
        )
        patches = patches.permute(1, 4, 2, 5, 0, 3, 6)
        patches = patches.unsqueeze(5).expand(
            -1, -1, -1, -1, -1, temporal_patch_size, -1, -1
        )
        patches = patches.reshape(g_h * g_w, c * temporal_patch_size * patch_size * patch_size)
        merged.append(patches)
        grids.append([1, g_h, g_w])
    pixel_values = torch.cat(merged, dim=0)
    grid_thw = torch.tensor(grids, dtype=torch.long, device=pixel_values.device)
    return pixel_values, grid_thw


# ---------------------------------------------------------------------------
# Qwen3.5 vision modules
# ---------------------------------------------------------------------------


def rotate_half(x: torch.Tensor) -> torch.Tensor:
    x1 = x[..., : x.shape[-1] // 2]
    x2 = x[..., x.shape[-1] // 2 :]
    return torch.cat((-x2, x1), dim=-1)


def apply_rotary_pos_emb_vision(
    q: torch.Tensor,
    k: torch.Tensor,
    cos: torch.Tensor,
    sin: torch.Tensor,
) -> Tuple[torch.Tensor, torch.Tensor]:
    orig_q_dtype, orig_k_dtype = q.dtype, k.dtype
    q, k = q.float(), k.float()
    cos = cos.unsqueeze(-2).float()
    sin = sin.unsqueeze(-2).float()
    q_embed = (q * cos) + (rotate_half(q) * sin)
    k_embed = (k * cos) + (rotate_half(k) * sin)
    return q_embed.to(orig_q_dtype), k_embed.to(orig_k_dtype)


class QwenVisionRotaryEmbedding(nn.Module):
    """Axial 2D vision RoPE matching Qwen3.5."""

    def __init__(self, head_dim: int, theta: float = 10000.0) -> None:
        super().__init__()
        spatial_dim = head_dim // 2
        inv_freq = 1.0 / (
            theta ** (torch.arange(0, spatial_dim, 2, dtype=torch.float) / spatial_dim)
        )
        self.register_buffer("inv_freq", inv_freq, persistent=False)

    def forward(
        self, position_ids: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        freqs = position_ids[..., None].float() * self.inv_freq.float()
        cos, sin = freqs.cos(), freqs.sin()
        cos_h, cos_w = cos[:, 0], cos[:, 1]
        sin_h, sin_w = sin[:, 0], sin[:, 1]
        cos = torch.cat((cos_h, cos_w), dim=-1)
        sin = torch.cat((sin_h, sin_w), dim=-1)
        return torch.cat((cos, cos), dim=-1), torch.cat((sin, sin), dim=-1)


class QwenVisionPatchEmbed(nn.Module):
    def __init__(self, config: QwenVisualConfig) -> None:
        super().__init__()
        self.patch_size = config.patch_size
        self.temporal_patch_size = config.temporal_patch_size
        self.in_channels = config.in_channels
        self.embed_dim = config.hidden_size
        kernel_size = [
            self.temporal_patch_size,
            self.patch_size,
            self.patch_size,
        ]
        self.proj = nn.Conv3d(
            self.in_channels,
            self.embed_dim,
            kernel_size=kernel_size,
            stride=kernel_size,
            bias=True,
        )

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        target_dtype = self.proj.weight.dtype
        hidden_states = hidden_states.view(
            -1,
            self.in_channels,
            self.temporal_patch_size,
            self.patch_size,
            self.patch_size,
        )
        return self.proj(hidden_states.to(dtype=target_dtype)).reshape(
            -1, self.embed_dim
        )


class QwenVisionPatchMerger(nn.Module):
    def __init__(self, config: QwenVisualConfig) -> None:
        super().__init__()
        self.hidden_size = config.hidden_size * (config.spatial_merge_size**2)
        self.norm = nn.LayerNorm(config.hidden_size, eps=1e-6)
        self.linear_fc1 = nn.Linear(self.hidden_size, self.hidden_size)
        self.linear_fc2 = nn.Linear(self.hidden_size, config.out_hidden_size)
        self.act_fn = nn.GELU(approximate="tanh")

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.norm(x).view(-1, self.hidden_size)
        x = self.linear_fc2(self.act_fn(self.linear_fc1(x)))
        return x


class QwenVisionMLP(nn.Module):
    def __init__(self, config: QwenVisualConfig) -> None:
        super().__init__()
        self.linear_fc1 = nn.Linear(
            config.hidden_size, config.intermediate_size, bias=True
        )
        self.linear_fc2 = nn.Linear(
            config.intermediate_size, config.hidden_size, bias=True
        )
        self.act = config.hidden_act

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.linear_fc1(x)
        if self.act == "gelu_pytorch_tanh":
            x = F.gelu(x, approximate="tanh")
        elif self.act == "gelu":
            x = F.gelu(x)
        elif self.act == "silu":
            x = F.silu(x)
        else:
            raise ValueError("unsupported vision activation %r" % (self.act,))
        return self.linear_fc2(x)


class QwenVisionAttention(nn.Module):
    def __init__(self, config: QwenVisualConfig) -> None:
        super().__init__()
        self.dim = config.hidden_size
        self.num_heads = config.num_heads
        self.head_dim = self.dim // self.num_heads
        self.qkv = nn.Linear(self.dim, self.dim * 3, bias=True)
        self.proj = nn.Linear(self.dim, self.dim)
        self.scaling = self.head_dim**-0.5

    def forward(
        self,
        hidden_states: torch.Tensor,
        cu_seqlens: torch.Tensor,
        position_embeddings: Tuple[torch.Tensor, torch.Tensor],
    ) -> torch.Tensor:
        seq_length = hidden_states.shape[0]
        q, k, v = (
            self.qkv(hidden_states)
            .reshape(seq_length, 3, self.num_heads, self.head_dim)
            .permute(1, 0, 2, 3)
            .unbind(0)
        )
        cos, sin = position_embeddings
        q, k = apply_rotary_pos_emb_vision(q, k, cos, sin)

        outputs = []
        bounds = cu_seqlens.tolist()
        for start, end in zip(bounds[:-1], bounds[1:]):
            if end <= start:
                continue
            q_i = q[start:end].transpose(0, 1).unsqueeze(0)
            k_i = k[start:end].transpose(0, 1).unsqueeze(0)
            v_i = v[start:end].transpose(0, 1).unsqueeze(0)
            out_i = F.scaled_dot_product_attention(
                q_i, k_i, v_i, is_causal=False
            )
            outputs.append(out_i.squeeze(0).transpose(0, 1))
        attn_output = torch.cat(outputs, dim=0).reshape(seq_length, -1)
        return self.proj(attn_output)


class QwenVisionBlock(nn.Module):
    def __init__(self, config: QwenVisualConfig) -> None:
        super().__init__()
        self.norm1 = nn.LayerNorm(config.hidden_size, eps=1e-6)
        self.norm2 = nn.LayerNorm(config.hidden_size, eps=1e-6)
        self.attn = QwenVisionAttention(config)
        self.mlp = QwenVisionMLP(config)

    def forward(
        self,
        hidden_states: torch.Tensor,
        cu_seqlens: torch.Tensor,
        position_embeddings: Tuple[torch.Tensor, torch.Tensor],
    ) -> torch.Tensor:
        hidden_states = hidden_states + self.attn(
            self.norm1(hidden_states),
            cu_seqlens=cu_seqlens,
            position_embeddings=position_embeddings,
        )
        hidden_states = hidden_states + self.mlp(self.norm2(hidden_states))
        return hidden_states


class QwenVisualTower(nn.Module):
    """Dynamic-resolution Qwen3.5-style visual tower.

    ``forward(pixel_values, grid_thw)`` is the low-level Qwen interface.
    ``encode_images(images)`` accepts a list of [3, H, W] tensors (or a
    [B, 3, H, W] tensor), resizes each image per the Qwen pixel budget, and
    returns one merged-token tensor per image.
    """

    def __init__(self, config: QwenVisualConfig) -> None:
        super().__init__()
        self.config = config
        self.spatial_merge_size = config.spatial_merge_size
        self.spatial_merge_unit = self.spatial_merge_size**2
        self.patch_size = config.patch_size
        self.temporal_patch_size = config.temporal_patch_size

        self.patch_embed = QwenVisionPatchEmbed(config)
        self.pos_embed = nn.Embedding(
            config.num_position_embeddings, config.hidden_size
        )
        self.num_grid_per_side = int(config.num_position_embeddings**0.5)
        self.rotary_pos_emb = QwenVisionRotaryEmbedding(
            config.head_dim, theta=config.rope_theta
        )
        self.blocks = nn.ModuleList(
            [QwenVisionBlock(config) for _ in range(config.depth)]
        )
        self.merger = QwenVisionPatchMerger(config)
        self.apply(self._init_weights)

    def _init_weights(self, module: nn.Module) -> None:
        std = self.config.initializer_range
        if isinstance(module, nn.Linear):
            nn.init.normal_(module.weight, mean=0.0, std=std)
            if module.bias is not None:
                nn.init.zeros_(module.bias)
        elif isinstance(module, nn.Embedding):
            nn.init.normal_(module.weight, mean=0.0, std=std)
        elif isinstance(module, nn.Conv3d):
            nn.init.normal_(module.weight, mean=0.0, std=std)
            if module.bias is not None:
                nn.init.zeros_(module.bias)
        elif isinstance(module, nn.LayerNorm):
            nn.init.ones_(module.weight)
            nn.init.zeros_(module.bias)

    def forward(
        self,
        pixel_values: torch.Tensor,
        grid_thw: torch.Tensor,
    ) -> torch.Tensor:
        """Encode packed patches and return merged tokens.

        Args:
            pixel_values: ``[total_patches, C*T*P*P]`` from ``patchify_images``.
            grid_thw: ``[num_images, 3]`` with rows ``[1, grid_h, grid_w]``.
        """
        if grid_thw.dim() != 2 or grid_thw.shape[1] != 3:
            raise ValueError("grid_thw must be [num_images, 3]")
        expected = int(
            (grid_thw[:, 0] * grid_thw[:, 1] * grid_thw[:, 2]).sum().item()
        )
        if pixel_values.size(0) != expected:
            raise ValueError(
                "pixel_values has %d patches, grid_thw expects %d"
                % (pixel_values.size(0), expected)
            )

        indices, weights = get_vision_interpolation_indices_and_weights(
            grid_thw,
            num_grid_per_side=self.num_grid_per_side,
            spatial_merge_size=self.spatial_merge_size,
            align_corners=True,
        )
        position_ids = get_vision_position_ids(
            grid_thw, self.spatial_merge_size
        )
        cu_seqlens = get_vision_cu_seqlens(grid_thw)

        hidden = self.patch_embed(pixel_values)
        pos = (self.pos_embed(indices) * weights[:, :, None]).sum(1)
        hidden = hidden + pos.to(hidden.dtype)
        position_embeddings = self.rotary_pos_emb(position_ids)

        for block in self.blocks:
            hidden = block(
                hidden,
                cu_seqlens=cu_seqlens,
                position_embeddings=position_embeddings,
            )
        return self.merger(hidden)

    def _resize_and_patchify(
        self,
        images: Sequence[torch.Tensor],
        normalize: bool = False,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        prepared = []
        factor = self.patch_size * self.spatial_merge_size
        for image in images:
            if image.dim() != 3 or image.size(0) != self.config.in_channels:
                raise ValueError("each image must be [3, H, W]")
            h, w = int(image.size(-2)), int(image.size(-1))
            new_h, new_w = smart_resize(
                h,
                w,
                factor=factor,
                min_pixels=self.config.min_pixels,
                max_pixels=self.config.max_pixels,
            )
            if (new_h, new_w) != (h, w):
                image = F.interpolate(
                    image.unsqueeze(0),
                    size=(new_h, new_w),
                    mode="bicubic",
                    align_corners=False,
                    antialias=True,
                ).squeeze(0)
            if normalize:
                image = (image - 0.5) / 0.5
            prepared.append(image)
        return patchify_images(
            prepared,
            patch_size=self.patch_size,
            temporal_patch_size=self.temporal_patch_size,
            spatial_merge_size=self.spatial_merge_size,
        )

    def encode_images(
        self,
        images,
        normalize: bool = False,
    ) -> Tuple[List[torch.Tensor], torch.Tensor]:
        """Encode images of possibly different sizes.

        Args:
            images: a list/tuple of ``[3, H, W]`` tensors, or a
                ``[B, 3, H, W]`` tensor.
            normalize: apply Qwen's ``mean=0.5, std=0.5`` normalization.

        Returns:
            ``tokens``: list with one ``[N_i, out_hidden_size]`` tensor per
            image.  ``N_i = (H_i/32) * (W_i/32)`` for the default patch and
            merge sizes.
            ``grid_thw``: the image grids before spatial merging.
        """
        if isinstance(images, torch.Tensor):
            if images.dim() == 4:
                image_list = [images[i] for i in range(images.size(0))]
            elif images.dim() == 3:
                image_list = [images]
            else:
                raise ValueError("images tensor must be [B,3,H,W] or [3,H,W]")
        else:
            image_list = list(images)
        pixel_values, grid_thw = self._resize_and_patchify(
            image_list, normalize=normalize
        )
        merged = self.forward(pixel_values, grid_thw)
        counts = (
            (grid_thw[:, 0] * (grid_thw[:, 1] // self.spatial_merge_size)
             * (grid_thw[:, 2] // self.spatial_merge_size))
            .tolist()
        )
        return list(torch.split(merged, counts, dim=0)), grid_thw

    def num_parameters(self, trainable_only: bool = True) -> int:
        parameters = self.parameters()
        if trainable_only:
            parameters = (p for p in parameters if p.requires_grad)
        return sum(p.numel() for p in parameters)


def load_qwen_vision_weights(tower: QwenVisualTower, model_dir: str) -> QwenVisualTower:
    """Load ``model.visual.*`` weights from a local Qwen3.5 checkpoint.

    Requires the optional ``safetensors`` package.  The tower config must match
    the checkpoint's vision config (the formal preset matches Qwen3.5-0.8B).
    """
    import glob
    import os

    from safetensors.torch import load_file

    files = sorted(glob.glob(os.path.join(model_dir, "*.safetensors")))
    if not files:
        raise FileNotFoundError("no .safetensors files in %s" % model_dir)
    visual_state = {}
    prefix = "model.visual."
    for path in files:
        for key, value in load_file(path).items():
            if key.startswith(prefix):
                visual_state[key[len(prefix):]] = value
    if not visual_state:
        raise ValueError("no model.visual.* keys found in %s" % model_dir)
    missing, unexpected = tower.load_state_dict(visual_state, strict=False)
    if missing or unexpected:
        raise RuntimeError(
            "Qwen vision weights do not match tower config: missing=%s unexpected=%s"
            % (list(missing)[:5], list(unexpected)[:5])
        )
    return tower
