"""Tests for the MiTA visual tower and unified sequence U assembly."""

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
    MPGVisualTower,
    MiTA_Attention,
    VisualTowerConfig,
    formal_visual_config,
    merge_modality_and_text,
    validation_visual_config,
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


def small_visual_config(use_flash=False):
    return VisualTowerConfig(
        image_size=16,
        patch_size=4,
        hidden_size=32,
        depth=2,
        num_heads=2,
        out_hidden_size=32,
        pool_size=2,
        kv_topk=2,
        use_flash=use_flash,
    )


def test_visual_presets_and_no_ape():
    val = validation_visual_config()
    assert val.grid_size == 14
    assert val.num_patches == 196
    assert val.out_hidden_size == 512
    with torch.device("meta"):
        val_tower = MPGVisualTower(val)
        formal_tower = MPGVisualTower(formal_visual_config())
    assert val_tower.num_parameters() == 14_689_280
    assert formal_tower.num_parameters() == 86_434_816
    assert not hasattr(val_tower, "pos_embed")
    print("  visual presets: validation 14,689,280; formal 86,434,816")


def test_visual_tower_forward_backward():
    torch.manual_seed(0)
    cfg = small_visual_config(use_flash=True)  # CPU auto uses the exact reference
    tower = MPGVisualTower(cfg)
    images = torch.randn(2, 3, cfg.image_size, cfg.image_size)
    out = tower(images)
    assert out.shape == (2, cfg.num_patches, cfg.out_hidden_size)
    out.square().mean().backward()
    assert tower.patch_embed.proj.weight.grad is not None
    assert tower.blocks[0].attn.qkv.weight.grad is not None
    assert tower.blocks[0].attn.qkv.weight.grad.abs().sum().item() > 0
    assert tower.cls_token.grad is not None
    print("  visual tower CPU forward/backward/shape OK")


def test_mita_cpu_and_cuda_paths():
    torch.manual_seed(1)
    attn = MiTA_Attention(
        32,
        num_heads=2,
        qkv_bias=True,
        pool_size=2,
        kv_topk=2,
        use_flash=False,
    )
    # 4x4 patch grid + one internal cls token -> N=17.
    x = torch.randn(1, 17, 32, requires_grad=True)
    y = attn(x)
    assert y.shape == x.shape
    y.square().mean().backward()
    assert attn.qkv.weight.grad is not None
    assert attn.qkv.weight.grad.abs().sum().item() > 0

    if not torch.cuda.is_available():
        print("  MiTA CPU path OK; CUDA unavailable")
        return

    flash = MiTA_Attention(
        32,
        num_heads=2,
        qkv_bias=True,
        pool_size=2,
        kv_topk=2,
        use_flash=True,
    ).cuda().half().eval()
    ref = MiTA_Attention(
        32,
        num_heads=2,
        qkv_bias=True,
        pool_size=2,
        kv_topk=2,
        use_flash=False,
    ).cuda().half().eval()
    ref.load_state_dict(flash.state_dict())
    xg = torch.randn(1, 17, 32, device="cuda", dtype=torch.float16)
    with torch.no_grad():
        yf = flash(xg)
        yr = ref(xg)
    assert yf.shape == yr.shape == xg.shape
    err = (yf - yr).abs().max().item()
    assert err < 5e-2, err
    print("  MiTA CPU path OK; CUDA flash/reference max_abs=%.3e" % err)


def test_unified_sequence_builder():
    torch.manual_seed(2)
    gen_cfg = small_generator_config()
    generator = MPGGenerator(gen_cfg)
    tower = MPGVisualTower(small_visual_config(use_flash=False))
    builder = ImageTextSequenceBuilder(generator, tower)

    images = torch.randn(2, 3, 16, 16)
    input_ids = torch.randint(0, gen_cfg.vocab_size, (2, 5))
    labels = torch.randint(0, gen_cfg.vocab_size, (2, 5))
    seq = builder.build(images, input_ids, labels)
    visual_tokens = tower(images).size(1)
    assert seq.inputs_embeds.shape == (2, visual_tokens + 5, 32)
    assert seq.labels.shape == (2, visual_tokens + 5)
    assert seq.modality_mask[:, :visual_tokens].all()
    assert not seq.modality_mask[:, visual_tokens:].any()
    assert (seq.labels[:, :visual_tokens] == -100).all()
    assert torch.equal(seq.labels[:, visual_tokens:], labels)

    out = generator(inputs_embeds=seq.inputs_embeds, labels=seq.labels)
    assert out.loss is not None and torch.isfinite(out.loss)
    out.loss.backward()
    assert tower.patch_embed.proj.weight.grad is not None
    assert tower.patch_embed.proj.weight.grad.abs().sum().item() > 0
    assert generator.token_embedding.weight.grad is not None

    # Text-only and extra-modality forms share the same helper.
    text_only = builder.build(input_ids=input_ids)
    assert text_only.inputs_embeds.shape == (2, 5, 32)
    assert not text_only.modality_mask.any()
    extra = torch.randn(2, 3, 32)
    merged = builder.build(
        input_ids=input_ids, extra_modality_tokens=[extra]
    )
    assert merged.inputs_embeds.shape == (2, 8, 32)
    assert merged.modality_mask[:, :3].all()
    print("  image/text U assembly, labels mask, backward OK")


def test_merge_validation():
    mod = torch.randn(2, 4, 8)
    text = torch.randn(2, 3, 8)
    seq = merge_modality_and_text([mod], text)
    assert seq.inputs_embeds.shape == (2, 7, 8)
    assert seq.modality_mask.sum().item() == 8
    only = merge_modality_and_text([mod], None)
    assert only.inputs_embeds.shape == (2, 4, 8)
    try:
        merge_modality_and_text([mod], text, labels=torch.zeros(2, 4, dtype=torch.long))
    except ValueError:
        pass
    else:
        raise AssertionError("expected labels/text length mismatch")
    print("  merge_modality_and_text validation OK")


def main():
    test_visual_presets_and_no_ape()
    test_visual_tower_forward_backward()
    test_mita_cpu_and_cuda_paths()
    test_unified_sequence_builder()
    test_merge_validation()
    print("MPG visual tower + unified U tests: OK")


if __name__ == "__main__":
    main()
