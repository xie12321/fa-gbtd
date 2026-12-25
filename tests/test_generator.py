"""CPU tests for the MPG generator (KDA + Gated MLA + FA-GBTD)."""

import sys
from dataclasses import replace
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from mpg.models import (  # noqa: E402
    FAGBTDConfig,
    GatedMLAConfig,
    GeneratorConfig,
    KDAConfig,
    MPGGenerator,
    formal_config,
    validation_config,
)


def small_config(num_layers=5, hidden=32, vocab=128):
    return GeneratorConfig(
        vocab_size=vocab,
        hidden_size=hidden,
        num_layers=num_layers,
        kda=KDAConfig(
            hidden_size=hidden,
            num_heads=2,
            head_size=hidden // 2,
            short_conv_kernel=4,
            decay_rank=8,
            gmin=-5.0,
        ),
        mla=GatedMLAConfig(
            hidden_size=hidden,
            num_heads=2,
            head_size=hidden // 2,
            mla_latent_size=8,
        ),
        ffn=FAGBTDConfig(
            hidden_size=hidden,
            pre_dim=64,
            num_blocks=2,
            mlp_width=24,
            btd_blocks=2,
            btd_ranks=(2, 2, 3),
            btd_kernel=False,
        ),
    )


def test_architecture_and_configs():
    cfg = validation_config()
    types = cfg.attention_types()
    assert len(types) == 13
    assert types.count("kda") == 9
    assert types.count("mla") == 4
    assert types[3:4] == ("mla",)
    assert types[7:8] == ("mla",)
    assert types[11:] == ("mla", "mla")
    assert cfg.tie_word_embeddings is True

    # The validation model is the ~50M class and the formal model ~500M.
    val = MPGGenerator(replace(cfg, ffn=replace(cfg.ffn, btd_kernel=False)))
    val_params = val.num_parameters()
    assert 40_000_000 < val_params < 60_000_000, val_params
    assert val.lm_head.weight is val.token_embedding.weight
    print("  validation params:", val_params)

    with torch.device("meta"):
        formal = MPGGenerator(formal_config())
    formal_params = formal.num_parameters()
    assert 450_000_000 < formal_params < 550_000_000, formal_params
    print("  formal params:", formal_params)
    print("  generator architecture/config OK")


def test_forward_backward_and_multimodal_embeds():
    torch.manual_seed(0)
    cfg = small_config()
    model = MPGGenerator(cfg)
    ids = torch.randint(0, cfg.vocab_size, (2, 5))
    out = model(ids, labels=ids)
    assert out.logits.shape == (2, 5, cfg.vocab_size)
    assert out.loss is not None and torch.isfinite(out.loss)
    out.loss.backward()
    assert model.token_embedding.weight.grad is not None
    assert model.layers[0].mixer.q_proj.weight.grad is not None
    assert model.layers[0].ffn.pre.weight.grad is not None
    assert model.layers[0].ffn.gbtd.btd_core.grad is not None
    assert model.layers[3].mixer.q_proj.weight.grad is not None
    assert model.final_norm.weight.grad is not None

    # Direct multimodal input: modality-tower tokens + text embeddings merged
    # before the generator; no tokenizer or text-only assumption is required.
    embeds = torch.randn(1, 4, cfg.hidden_size)
    out2 = model(inputs_embeds=embeds)
    assert out2.logits.shape == (1, 4, cfg.vocab_size)
    assert out2.loss is None
    print("  generator forward/backward/multimodal embeds OK")


def test_step_matches_full_forward():
    torch.manual_seed(1)
    cfg = small_config(num_layers=9)
    model = MPGGenerator(cfg).eval()
    ids = torch.randint(0, cfg.vocab_size, (2, 6))
    with torch.no_grad():
        full = model(ids).logits
        cache = None
        pieces = []
        for position in range(ids.size(1)):
            piece, cache = model.forward_step(
                input_ids=ids[:, position : position + 1], cache=cache
            )
            pieces.append(piece)
        stepped = torch.cat(pieces, dim=1)
    err = (full - stepped).abs().max().item()
    assert err < 1e-5, err
    print("  KDA/MLA forward_step cache parity OK, max_abs=%.2e" % err)

    # The same check with multimodal embeddings as the sequence.
    embeds = torch.randn(1, 5, cfg.hidden_size)
    with torch.no_grad():
        full_e = model(inputs_embeds=embeds).logits
        cache = None
        pieces = []
        for position in range(embeds.size(1)):
            piece, cache = model.forward_step(
                inputs_embeds=embeds[:, position : position + 1], cache=cache
            )
            pieces.append(piece)
        stepped_e = torch.cat(pieces, dim=1)
    err2 = (full_e - stepped_e).abs().max().item()
    assert err2 < 1e-5, err2
    print("  multimodal embeds step parity OK, max_abs=%.2e" % err2)


def test_generate_with_ids_and_embeds():
    torch.manual_seed(2)
    cfg = small_config()
    model = MPGGenerator(cfg).eval()
    ids = torch.randint(0, cfg.vocab_size, (1, 3))
    out = model.generate(ids, max_new_tokens=3, temperature=1.0, top_k=8)
    assert out.shape == (1, 6)
    assert out[:, :3].tolist() == ids.tolist()
    assert int(out.min()) >= 0 and int(out.max()) < cfg.vocab_size

    embeds = torch.randn(1, 3, cfg.hidden_size)
    out_e = model.generate(
        inputs_embeds=embeds, max_new_tokens=2, temperature=1.0, top_k=8
    )
    assert out_e.shape == (1, 2)
    assert int(out_e.min()) >= 0 and int(out_e.max()) < cfg.vocab_size
    print("  generation with ids/embeds OK")


def main():
    test_architecture_and_configs()
    test_forward_backward_and_multimodal_embeds()
    test_step_matches_full_forward()
    test_generate_with_ids_and_embeds()
    print("MPG generator tests: OK")


if __name__ == "__main__":
    main()
