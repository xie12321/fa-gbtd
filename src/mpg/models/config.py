"""Configuration for the MPG generator (v0).

The generator is the text decoder of MPG.  It is deliberately independent of
the modality towers: modality towers produce tokens that are concatenated with
text token embeddings before entering this decoder.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Tuple


@dataclass
class KDAConfig:
    """Kimi Delta Attention (KDA) configuration."""

    hidden_size: int
    num_heads: int
    head_size: int
    short_conv_kernel: int = 4
    decay_rank: int = 32
    gmin: float = -5.0


@dataclass
class GatedMLAConfig:
    """NoPE gated low-rank-KV attention configuration."""

    hidden_size: int
    num_heads: int
    head_size: int
    mla_latent_size: int = 128


@dataclass
class FAGBTDConfig:
    """FA-GBTD FFN configuration.

    ``pre_dim`` is the width of the GELU input pre-projection.  V always reads
    the original transformer-stream ``x`` so the context branch is not mixed
    into the local grouped MLP.
    """

    hidden_size: int
    pre_dim: int = 0
    num_blocks: int = 4
    mlp_width: int = 0
    btd_blocks: int = 6
    btd_ranks: Tuple[int, int, int] = (17, 17, 17)
    act: str = "gelu"
    shared_vpq: bool = True
    core_init: str = "diag"
    out_bias: bool = False
    btd_kernel: bool = True


@dataclass
class VisualTowerConfig:
    """NoPE MiTA visual tower configuration."""

    image_size: int = 224
    patch_size: int = 16
    hidden_size: int = 768
    depth: int = 12
    num_heads: int = 12
    mlp_ratio: float = 4.0
    out_hidden_size: int = 1024
    pool_size: int = 5
    kv_topk: int = 5
    drop_rate: float = 0.0
    attn_drop: float = 0.0
    drop_path: float = 0.0
    use_flash: bool = True

    def __post_init__(self) -> None:
        if self.image_size <= 0 or self.patch_size <= 0:
            raise ValueError("image_size and patch_size must be positive")
        if self.image_size % self.patch_size != 0:
            raise ValueError("image_size must be divisible by patch_size")
        if self.hidden_size <= 0 or self.out_hidden_size <= 0:
            raise ValueError("visual hidden sizes must be positive")
        if self.hidden_size % self.num_heads != 0:
            raise ValueError("visual hidden_size must be divisible by num_heads")
        if self.depth <= 0:
            raise ValueError("depth must be positive")
        if self.pool_size <= 0 or self.kv_topk <= 0:
            raise ValueError("pool_size and kv_topk must be positive")
        if self.mlp_ratio <= 0:
            raise ValueError("mlp_ratio must be positive")

    @property
    def grid_size(self) -> int:
        return self.image_size // self.patch_size

    @property
    def num_patches(self) -> int:
        return self.grid_size * self.grid_size


@dataclass
class QwenVisualConfig:
    """Qwen3.5-style dynamic-resolution visual tower configuration.

    The tower mirrors Qwen3.5's vision encoder: 3D patch embedding, learned
    2D position embeddings interpolated per image grid, axial 2D RoPE, and
    a 2x2 spatial merger.  The input image size is not fixed.
    """

    patch_size: int = 16
    temporal_patch_size: int = 2
    in_channels: int = 3
    hidden_size: int = 768
    intermediate_size: int = 3072
    num_heads: int = 12
    depth: int = 12
    out_hidden_size: int = 1024
    hidden_act: str = "gelu_pytorch_tanh"
    spatial_merge_size: int = 2
    num_position_embeddings: int = 2304
    initializer_range: float = 0.02
    rope_theta: float = 10000.0
    min_pixels: int = 65536
    max_pixels: int = 16777216

    def __post_init__(self) -> None:
        if self.patch_size <= 0 or self.temporal_patch_size <= 0:
            raise ValueError("patch sizes must be positive")
        if self.hidden_size <= 0 or self.out_hidden_size <= 0:
            raise ValueError("visual hidden sizes must be positive")
        if self.hidden_size % self.num_heads != 0:
            raise ValueError("visual hidden_size must be divisible by num_heads")
        if self.depth <= 0:
            raise ValueError("depth must be positive")
        if self.spatial_merge_size <= 0:
            raise ValueError("spatial_merge_size must be positive")
        if self.num_position_embeddings <= 0:
            raise ValueError("num_position_embeddings must be positive")
        if self.min_pixels <= 0 or self.max_pixels < self.min_pixels:
            raise ValueError("invalid pixel budget")

    @property
    def head_dim(self) -> int:
        return self.hidden_size // self.num_heads


@dataclass
class GeneratorConfig:
    vocab_size: int
    hidden_size: int
    num_layers: int = 13
    kda: KDAConfig = field(default_factory=lambda: KDAConfig(0, 0, 0))
    mla: GatedMLAConfig = field(default_factory=lambda: GatedMLAConfig(0, 0, 0))
    ffn: FAGBTDConfig = field(default_factory=lambda: FAGBTDConfig(0))
    tie_word_embeddings: bool = True

    def __post_init__(self) -> None:
        if self.vocab_size <= 0 or self.hidden_size <= 0:
            raise ValueError("vocab_size and hidden_size must be positive")
        if self.num_layers <= 0:
            raise ValueError("num_layers must be positive")
        if (self.num_layers - 1) % 4 != 0:
            raise ValueError(
                "num_layers must be 4n + 1 (3 KDA + 1 Gated MLA, repeated, "
                "plus a final Gated MLA); got %d" % self.num_layers
            )
        if self.kda.hidden_size != self.hidden_size:
            raise ValueError("kda.hidden_size must equal hidden_size")
        if self.mla.hidden_size != self.hidden_size:
            raise ValueError("mla.hidden_size must equal hidden_size")
        if self.ffn.hidden_size != self.hidden_size:
            raise ValueError("ffn.hidden_size must equal hidden_size")
        if self.kda.num_heads * self.kda.head_size != self.hidden_size:
            raise ValueError("kda.num_heads * kda.head_size must equal hidden_size")
        if self.mla.num_heads * self.mla.head_size != self.hidden_size:
            raise ValueError("mla.num_heads * mla.head_size must equal hidden_size")
        if self.kda.decay_rank <= 0:
            raise ValueError("kda.decay_rank must be positive")
        if self.mla.mla_latent_size <= 0:
            raise ValueError("mla.mla_latent_size must be positive")
        if self.ffn.pre_dim < 0:
            raise ValueError("ffn.pre_dim must be non-negative")
        ffn_dim = self.ffn.pre_dim if self.ffn.pre_dim > 0 else self.hidden_size
        if ffn_dim % self.ffn.num_blocks != 0:
            raise ValueError("FA-GBTD input width must be divisible by num_blocks")
        if self.ffn.mlp_width <= 0:
            raise ValueError("ffn.mlp_width must be positive")
        if self.ffn.btd_blocks <= 0:
            raise ValueError("ffn.btd_blocks must be positive")
        if len(self.ffn.btd_ranks) != 3 or any(
            int(r) <= 0 for r in self.ffn.btd_ranks
        ):
            raise ValueError("ffn.btd_ranks must be three positive integers")

    def attention_types(self) -> Tuple[str, ...]:
        """Return the layer type sequence: KDA, KDA, KDA, MLA, ... MLA."""
        types = []
        for index in range(self.num_layers - 1):
            types.append("kda" if index % 4 != 3 else "mla")
        types.append("mla")
        return tuple(types)


def validation_config() -> GeneratorConfig:
    """~50M-class validation decoder (13 layers, tied embeddings)."""

    hidden = 512
    return GeneratorConfig(
        vocab_size=16384,
        hidden_size=hidden,
        num_layers=13,
        kda=KDAConfig(
            hidden_size=hidden,
            num_heads=8,
            head_size=64,
            short_conv_kernel=4,
            decay_rank=32,
            gmin=-5.0,
        ),
        mla=GatedMLAConfig(
            hidden_size=hidden,
            num_heads=8,
            head_size=64,
            mla_latent_size=128,
        ),
        ffn=FAGBTDConfig(
            hidden_size=hidden,
            pre_dim=1280,
            num_blocks=4,
            mlp_width=640,
            btd_blocks=6,
            btd_ranks=(17, 17, 17),
            btd_kernel=True,
        ),
        tie_word_embeddings=True,
    )


def formal_config() -> GeneratorConfig:
    """~500M-class formal decoder (13 layers, tied embeddings)."""

    hidden = 1024
    return GeneratorConfig(
        vocab_size=248320,
        hidden_size=hidden,
        num_layers=13,
        kda=KDAConfig(
            hidden_size=hidden,
            num_heads=8,
            head_size=128,
            short_conv_kernel=4,
            decay_rank=64,
            gmin=-5.0,
        ),
        mla=GatedMLAConfig(
            hidden_size=hidden,
            num_heads=8,
            head_size=128,
            mla_latent_size=256,
        ),
        ffn=FAGBTDConfig(
            hidden_size=hidden,
            pre_dim=4096,
            num_blocks=4,
            mlp_width=1792,
            btd_blocks=8,
            btd_ranks=(32, 32, 32),
            btd_kernel=True,
        ),
        tie_word_embeddings=True,
    )


def validation_visual_config() -> VisualTowerConfig:
    """8-layer MiTA visual tower for the ~50M generator."""

    return VisualTowerConfig(
        image_size=224,
        patch_size=16,
        hidden_size=384,
        depth=8,
        num_heads=6,
        mlp_ratio=4.0,
        out_hidden_size=512,
        pool_size=5,
        kv_topk=5,
    )


def formal_visual_config() -> VisualTowerConfig:
    """12-layer MiTA visual tower for the ~500M generator."""

    return VisualTowerConfig(
        image_size=224,
        patch_size=16,
        hidden_size=768,
        depth=12,
        num_heads=12,
        mlp_ratio=4.0,
        out_hidden_size=1024,
        pool_size=5,
        kv_topk=5,
    )


def validation_qwen_visual_config() -> QwenVisualConfig:
    """8-layer Qwen3.5-style dynamic visual tower for the validation model."""

    return QwenVisualConfig(
        hidden_size=384,
        intermediate_size=1536,
        num_heads=6,
        depth=8,
        out_hidden_size=512,
    )


def formal_qwen_visual_config() -> QwenVisualConfig:
    """Qwen3.5-0.8B visual tower configuration for the formal model."""

    return QwenVisualConfig(
        hidden_size=768,
        intermediate_size=3072,
        num_heads=12,
        depth=12,
        out_hidden_size=1024,
    )
