"""NoPE MiTA visual tower for MPG.

The tower is a standard ViT-shaped encoder with:
  * 16x16 convolutional patch embedding,
  * one internal cls token (required by the MiTA pooling layout),
  * MiTA attention in every block,
  * no absolute or relative position embedding,
  * a final projection to the generator hidden size.

Only patch tokens are returned to the unified sequence U.
"""

from __future__ import annotations

import torch
import torch.nn as nn

from .config import VisualTowerConfig
from .mita_attention import MiTA_Attention


class DropPath(nn.Module):
    def __init__(self, drop_prob: float = 0.0) -> None:
        super().__init__()
        self.drop_prob = float(drop_prob)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.drop_prob == 0.0 or not self.training:
            return x
        keep_prob = 1.0 - self.drop_prob
        shape = (x.shape[0],) + (1,) * (x.ndim - 1)
        random_tensor = keep_prob + torch.rand(
            shape, dtype=x.dtype, device=x.device
        )
        random_tensor.floor_()
        return x.div(keep_prob) * random_tensor


class PatchEmbed(nn.Module):
    def __init__(self, image_size: int, patch_size: int, hidden_size: int) -> None:
        super().__init__()
        self.image_size = image_size
        self.patch_size = patch_size
        self.grid_size = image_size // patch_size
        self.num_patches = self.grid_size * self.grid_size
        self.proj = nn.Conv2d(
            3, hidden_size, kernel_size=patch_size, stride=patch_size
        )

    def forward(self, pixel_values: torch.Tensor) -> torch.Tensor:
        if pixel_values.dim() != 4:
            raise ValueError(
                "pixel_values must be [B, 3, H, W], got %s"
                % (tuple(pixel_values.shape),)
            )
        if pixel_values.shape[1] != 3:
            raise ValueError("pixel_values must have 3 channels")
        if pixel_values.shape[-2:] != (self.image_size, self.image_size):
            raise ValueError(
                "expected image size %dx%d, got %s"
                % (
                    self.image_size,
                    self.image_size,
                    tuple(pixel_values.shape[-2:]),
                )
            )
        x = self.proj(pixel_values)
        x = x.flatten(2).transpose(1, 2)
        return x


class Mlp(nn.Module):
    def __init__(
        self,
        in_features: int,
        hidden_features: int,
        drop: float = 0.0,
    ) -> None:
        super().__init__()
        self.fc1 = nn.Linear(in_features, hidden_features)
        self.act = nn.GELU()
        self.fc2 = nn.Linear(hidden_features, in_features)
        self.drop = nn.Dropout(drop)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.drop(self.fc2(self.drop(self.act(self.fc1(x)))))


class VisualBlock(nn.Module):
    def __init__(self, config: VisualTowerConfig) -> None:
        super().__init__()
        self.norm1 = nn.LayerNorm(config.hidden_size, eps=1e-6)
        self.attn = MiTA_Attention(
            dim=config.hidden_size,
            num_heads=config.num_heads,
            qkv_bias=True,
            qk_norm=False,
            proj_bias=True,
            attn_drop=config.attn_drop,
            proj_drop=config.drop_rate,
            pool_size=config.pool_size,
            kv_topk=config.kv_topk,
            use_flash=config.use_flash,
        )
        self.drop_path1 = DropPath(config.drop_path)
        self.norm2 = nn.LayerNorm(config.hidden_size, eps=1e-6)
        self.mlp = Mlp(
            config.hidden_size,
            int(config.hidden_size * config.mlp_ratio),
            drop=config.drop_rate,
        )
        self.drop_path2 = DropPath(config.drop_path)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x + self.drop_path1(self.attn(self.norm1(x)))
        x = x + self.drop_path2(self.mlp(self.norm2(x)))
        return x


class MPGVisualTower(nn.Module):
    """MiTA visual encoder; returns contextual patch tokens, no APE/RoPE."""

    def __init__(self, config: VisualTowerConfig) -> None:
        super().__init__()
        self.config = config
        self.patch_embed = PatchEmbed(
            config.image_size, config.patch_size, config.hidden_size
        )
        self.cls_token = nn.Parameter(torch.zeros(1, 1, config.hidden_size))
        self.pos_drop = nn.Dropout(config.drop_rate)
        self.blocks = nn.ModuleList(
            VisualBlock(config) for _ in range(config.depth)
        )
        self.norm = nn.LayerNorm(config.hidden_size, eps=1e-6)
        self.out_proj = nn.Linear(
            config.hidden_size, config.out_hidden_size, bias=True
        )
        self.apply(self._init_weights)

    @staticmethod
    def _init_weights(module: nn.Module) -> None:
        if isinstance(module, nn.Linear):
            nn.init.normal_(module.weight, mean=0.0, std=0.02)
            if module.bias is not None:
                nn.init.zeros_(module.bias)
        elif isinstance(module, nn.Conv2d):
            nn.init.normal_(module.weight, mean=0.0, std=0.02)
            if module.bias is not None:
                nn.init.zeros_(module.bias)
        elif isinstance(module, nn.LayerNorm):
            nn.init.ones_(module.weight)
            nn.init.zeros_(module.bias)
        elif isinstance(module, MPGVisualTower):
            nn.init.normal_(module.cls_token, mean=0.0, std=0.02)

    def forward(
        self,
        pixel_values: torch.Tensor,
        return_cls: bool = False,
    ) -> torch.Tensor:
        x = self.patch_embed(pixel_values)
        batch = x.size(0)
        cls = self.cls_token.expand(batch, -1, -1)
        x = torch.cat((cls, x), dim=1)
        # Deliberately no position embedding: NoPE for the whole model.
        x = self.pos_drop(x)
        for block in self.blocks:
            x = block(x)
        x = self.norm(x)
        tokens = x if return_cls else x[:, 1:]
        return self.out_proj(tokens)

    def num_parameters(self, trainable_only: bool = True) -> int:
        parameters = self.parameters()
        if trainable_only:
            parameters = (
                parameter for parameter in parameters if parameter.requires_grad
            )
        return sum(parameter.numel() for parameter in parameters)
