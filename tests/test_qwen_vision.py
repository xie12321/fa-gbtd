"""Tests for the dynamic-resolution Qwen3.5-style visual tower and ragged U."""

import sys
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from mpg.models import (  # noqa: E402
    FAGBTDConfig,
    GatedMLAConfig,
    GeneratorConfig,
    ImageTextSequenceBuilder,
    KDAConfig,
    MPGGenerator,
    QwenVisualConfig,
    QwenVisualTower,
    formal_qwen_visual_config,
    validation_qwen_visual_config,
)


def small_generator_config():
    return GeneratorConfig(
        vocab_size=128,
        hidden_size=32,
        num_layers=5,
        kda=KDAConfig(32, 2, 16, decay_rank=8),
        mla=GatedMLAConfig(32, 2, 16, mla_latent_size=8),
        ffn=FAGBTDConfig(
            32,
            pre_dim=64,
            num_blocks=2,
            mlp_width=24,
            btd_blocks=2,
            btd_ranks=(2, 2, 3),
            btd_kernel=False,
        ),
    )


def small_qwen_config():
    return QwenVisualConfig(
        patch_size=4,
        temporal_patch_size=2,
        hidden_size=32,
        intermediate_size=64,
        num_heads=2,
        depth=2,
        out_hidden_size=32,
        num_position_embeddings=64,
        min_pixels=256,
        max_pixels=4096,
    )


def test_qwen_presets():
    val = validation_qwen_visual_config()
    formal = formal_qwen_visual_config()
    assert val.out_hidden_size == 512
    assert formal.out_hidden_size == 1024
    assert formal.hidden_size == 768 and formal.depth == 12
    with torch.device("meta"):
        val_tower = QwenVisualTower(val)
        formal_tower = QwenVisualTower(formal)
    assert val_tower.num_parameters() == 18_819_200
    assert formal_tower.num_parameters() == 100_592_896
    print("  Qwen visual presets: validation 18,819,200; formal 100,592,896")


def test_qwen_dynamic_forward_backward():
    torch.manual_seed(0)
    tower = QwenVisualTower(small_qwen_config())
    # Different aspect ratios and resolutions in one list.
    images = [
        torch.randn(3, 16, 16),  # 4x4 patches -> 2x2 merged = 4 tokens
        torch.randn(3, 16, 32),  # 4x8 patches -> 2x4 merged = 8 tokens
    ]
    tokens, grid = tower.encode_images(images)
    assert grid.tolist() == [[1, 4, 4], [1, 4, 8]]
    assert [t.shape for t in tokens] == [(4, 32), (8, 32)]
    assert all(t.requires_grad for t in tokens)
    merged = torch.cat(tokens, dim=0)
    assert merged.shape == (12, 32)
    merged.square().mean().backward()
    assert tower.patch_embed.proj.weight.grad is not None
    assert tower.blocks[0].attn.qkv.weight.grad is not None
    assert tower.blocks[0].attn.qkv.weight.grad.abs().sum().item() > 0
    # Qwen tower carries learned positions and 2D RoPE; only decoder is NoPE.
    assert hasattr(tower, "pos_embed")
    print("  Qwen dynamic images: grid + ragged tokens + backward OK")


def test_qwen_unified_sequence_variable():
    torch.manual_seed(1)
    gen_cfg = small_generator_config()
    generator = MPGGenerator(gen_cfg)
    tower = QwenVisualTower(small_qwen_config())
    builder = ImageTextSequenceBuilder(generator, tower)

    images = [torch.randn(3, 16, 16), torch.randn(3, 16, 32)]
    input_ids = torch.randint(0, gen_cfg.vocab_size, (2, 5))
    labels = torch.randint(0, gen_cfg.vocab_size, (2, 5))
    seq = builder.build(images, input_ids, labels=labels)
    # Visual token counts = 4 and 8; packed lengths = 9 and 13.
    assert seq.inputs_embeds.shape == (1, 22, 32)
    assert seq.cu_seqlens.tolist() == [0, 9, 22]
    assert seq.attention_mask is None
    assert seq.modality_mask.sum().item() == 12
    assert seq.labels.shape == (1, 22)
    assert (seq.labels[0, :4] == -100).all()
    assert torch.equal(seq.labels[0, 4:9], labels[0])
    assert (seq.labels[0, 9:17] == -100).all()
    assert torch.equal(seq.labels[0, 17:22], labels[1])

    out = generator(
        inputs_embeds=seq.inputs_embeds,
        labels=seq.labels,
        cu_seqlens=seq.cu_seqlens,
    )
    assert out.loss is not None and torch.isfinite(out.loss)
    out.loss.backward()
    assert tower.patch_embed.proj.weight.grad is not None
    assert tower.patch_embed.proj.weight.grad.abs().sum().item() > 0
    assert generator.token_embedding.weight.grad is not None

    # Packed forward must equal independent per-segment forwards.
    with torch.no_grad():
        packed_logits = generator(
            inputs_embeds=seq.inputs_embeds, cu_seqlens=seq.cu_seqlens
        ).logits
        first = generator(inputs_embeds=seq.inputs_embeds[:, :9]).logits
        second = generator(inputs_embeds=seq.inputs_embeds[:, 9:22]).logits
    combined = torch.cat([first, second], dim=1)
    assert torch.allclose(packed_logits, combined, atol=1e-5, rtol=1e-5)
    print("  packed Qwen U: cu_seqlens + generator loss/backward/equiv OK")


def test_qwen_extra_modality_and_text_only():
    torch.manual_seed(2)
    gen_cfg = small_generator_config()
    generator = MPGGenerator(gen_cfg)
    tower = QwenVisualTower(small_qwen_config())
    builder = ImageTextSequenceBuilder(generator, tower)
    images = [torch.randn(3, 16, 16), torch.randn(3, 16, 32)]
    input_ids = torch.randint(0, gen_cfg.vocab_size, (2, 5))
    extra = torch.randn(2, 3, 32)
    seq = builder.build(images, input_ids, extra_modality_tokens=[extra])
    # lengths: 4+3+5=12 and 8+3+5=16 -> packed 28.
    assert seq.inputs_embeds.shape == (1, 28, 32)
    assert seq.cu_seqlens.tolist() == [0, 12, 28]
    assert seq.modality_mask.sum().item() == 18

    text_only = builder.build(input_ids=input_ids)
    assert text_only.inputs_embeds.shape == (2, 5, 32)
    assert text_only.attention_mask.all()
    print("  Qwen extra modality + text-only packed U OK")


def test_generator_left_padding_rejected():
    torch.manual_seed(3)
    generator = MPGGenerator(small_generator_config())
    ids = torch.randint(0, 128, (2, 5))
    mask = torch.tensor([[1, 1, 1, 1, 1], [0, 1, 1, 1, 1]], dtype=torch.bool)
    try:
        generator(input_ids=ids, attention_mask=mask)
    except ValueError as error:
        assert "right-padded" in str(error)
    else:
        raise AssertionError("expected left padding to be rejected")
    print("  generator right-padded mask validation OK")


def main():
    test_qwen_presets()
    test_qwen_dynamic_forward_backward()
    test_qwen_unified_sequence_variable()
    test_qwen_extra_modality_and_text_only()
    test_generator_left_padding_rejected()
    print("MPG Qwen visual tower + packed U tests: OK")


if __name__ == "__main__":
    main()
