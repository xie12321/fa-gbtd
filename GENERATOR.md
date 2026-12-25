# MPG Generator v0

`MPGGenerator` is the decoder-only text generator of MPG.  It turns the
unified input sequence `U` into a next-token distribution over editable
modality text tokens (for example, image -> SVG text):

```text
U = [modality-tower tokens, text embedding tokens, ...]
G(U) -> text-token logits
```

The generator is not a captioner and does not own the semantic interpretation
of the image.  It is trained to reproduce a faithful editable code; the same
input sequence `U` is also read by the later predictor.  The predictor does not
read generator hidden states.

## Architecture

```text
13 decoder layers =
    [KDA, KDA, KDA, Gated MLA] x 3
    + Gated MLA
```

- 9 KDA layers + 4 Gated MLA layers.
- Every layer has the standard single-stream residual:

```text
x = x + TokenMixer(RMSNorm(x))
x = x + FA_GBTDFFN(RMSNorm(x))
```

- TokenMixer is `KimiDeltaAttention` (KDA) or `GatedMLA`.
- FFN is `FAGBTD` in every layer: GELU pre-projection (`pre_dim`), grouped
  local MLP, shared-PVQ block-term core, V reading the original stream `x`.
- `NoPE`: KDA uses its channel-wise decay; GatedMLA adds no RoPE and no
  absolute position embedding.
- No Attention Residuals, no SiTU-GLU, no MoE in v0.
- `lm_head` is tied to the token embedding when
  `tie_word_embeddings=True`.

## Configurations

| | validation | formal |
|---|---:|---:|
| layers | 13 | 13 |
| hidden size | 512 | 1024 |
| vocab size | 16,384 | 248,320 |
| tied embeddings | yes | yes |
| KDA heads x head size | 8 x 64 | 8 x 128 |
| KDA decay rank | 32 | 64 |
| MLA heads x head size | 8 x 64 | 8 x 128 |
| MLA latent size | 128 | 256 |
| FA pre_dim | 1280 | 4096 |
| FA groups / width | 4 / 640 | 4 / 1792 |
| FA BTD blocks / ranks | 6 / (17,17,17) | 8 / (32,32,32) |
| FA kernel | CUDA Triton path | CUDA Triton path |
| decoder parameters | 46,976,840 | 492,552,336 |

The validation size is allowed to float around 50M; the formal decoder is
~492.6M parameters after tied embeddings.

## Visual tower

The active visual tower is `QwenVisualTower`, a dynamic-resolution Qwen3.5
vision encoder:

- 16x16 patch embedding, `temporal_patch_size=2` (an image is repeated);
- learned 2D position grid (`num_position_embeddings=2304`) interpolated
  bilinearly to each image's actual `(H, W)` grid;
- axial 2D vision RoPE and variable-length packed attention;
- 2x2 spatial merger, so `N_tokens = (H/32) * (W/32)` for the default
  patch/merge sizes;
- no fixed `image_size`; image dimensions are resized to a multiple of
  `patch_size * spatial_merge_size` within the configured pixel budget.

| | validation | formal |
|---|---:|---:|
| layers | 8 | 12 |
| hidden size | 384 | 768 |
| heads | 6 | 12 |
| intermediate size | 1536 | 3072 |
| output width | 512 | 1024 |
| parameters | 18,819,200 | 100,592,896 |

This tower has learned positions and 2D RoPE.  The NoPE requirement is only
on the generator trunk.  The earlier `MPGVisualTower` (MiTA, fixed 224x224,
no positions) remains in the tree as a legacy option, but the Qwen tower is
the one intended for the dynamic-resolution pipeline.

`load_qwen_vision_weights(tower, model_dir)` loads the `model.visual.*`
tensor weights from a local Qwen3.5 checkpoint when the optional
`safetensors` package is installed; the formal preset matches Qwen3.5-0.8B's
vision configuration.  Otherwise the tower is randomly initialized.

## U assembly

`ImageTextSequenceBuilder` produces the unified sequence and masks the visual
prefix out of the language loss:

```python
builder = ImageTextSequenceBuilder(generator, visual_tower)
seq = builder.build(images, input_ids, labels=text_labels)
# images may be a list of different-resolution [3, H, W] tensors for Qwen.
# seq.inputs_embeds: [1, total_tokens, C] (packed, no padding)
# seq.cu_seqlens: cumulative segment boundaries, Qwen-style packing
# seq.modality_mask: True for visual tokens
# seq.labels: -100 for visual tokens, text_labels for text tokens
out = generator(
    inputs_embeds=seq.inputs_embeds,
    labels=seq.labels,
    cu_seqlens=seq.cu_seqlens,
)
```

`merge_modality_and_text(modality_tokens, text_embeds, labels)` handles
same-length modality tensors.  `merge_variable_modality_and_text` handles
one ragged list per batch item by packing all items back-to-back and storing
Qwen-style `cu_seqlens`; there is no padding.  Text-only or extra-modality
prefixes use the same interface.  The builder is a plain helper (not a second
`nn.Module`); it shares the existing generator and visual tower parameters.

For a packed generator call, each segment is processed independently through
every layer: KDA state and short-convolution buffers start at zero for each
segment, GatedMLA is causal only inside its segment, and segments never see
each other.  The existing `attention_mask` path remains available for
non-packed calls.

## Code layout

- `src/mpg/models/config.py` — config dataclasses and the decoder/visual presets.
- `src/mpg/models/kda.py` — KDA and causal depthwise short convolution.
- `src/mpg/models/mla.py` — Gated MLA, low-rank KV latent, no position code.
- `src/mpg/models/ffn.py` — FA-GBTD FFN adapter.
- `src/mpg/models/generator.py` — `MPGDecoderLayer`, `MPGGenerator`, caches,
  generation, loss, packed `cu_seqlens`, right-padded mask fallback.
- `src/mpg/models/qwen_vision.py` — dynamic-resolution Qwen3.5 visual tower.
- `src/mpg/models/visual.py` — legacy fixed-224 no-APE MiTA visual tower.
- `src/mpg/models/mita_attention.py`, `mixed_attention.py` — vendored MiTA
  attention (with a pure-PyTorch fallback for CPU/fp32).
- `src/mpg/models/unified.py` — fixed/packed U merging,
  `ImageTextSequenceBuilder`, and `UnifiedSequence`.

## Usage

```python
import torch
from mpg.models import validation_config, MPGGenerator

cfg = validation_config()
model = MPGGenerator(cfg)

input_ids = torch.randint(0, cfg.vocab_size, (1, 8))
out = model(input_ids, labels=input_ids)
loss = out.loss
```

For a multimodal sequence, modality towers and the text embedding table are
concatenated before the generator:

```python
inputs_embeds = torch.cat([modality_tokens, text_embeddings], dim=1)
logits = model(inputs_embeds=inputs_embeds).logits
```

The same `inputs_embeds` layout is the intended input interface for the
predictor; no generator hidden state is passed to it.

## KDA runtime note

`kda.py` imports `fla.ops.kda.chunk_kda` and uses it for CUDA training when
FLA is installed.  The exact recurrent delta-rule implementation from the
smol-kimi-k3 reference is kept as the CPU/fallback path and as the decode
path.  Install a compatible `fla-core` build for chunkwise CUDA training.

`FAGBTDConfig.btd_kernel=True` requires CUDA; use `False` for CPU-only tests.

## Tests

```bash
PYTHONPATH=src /home/xie/anaconda3/envs/mita/bin/python tests/test_generator.py
PYTHONPATH=src /home/xie/anaconda3/envs/mita/bin/python tests/test_visual_sequence.py
PYTHONPATH=src /home/xie/anaconda3/envs/mita/bin/python tests/test_qwen_vision.py
```

`test_generator.py` checks the 13-layer pattern, both parameter budgets,
forward/backward, multimodal `inputs_embeds`, cache parity between full
forward and token-by-token `forward_step` for KDA+GatedMLA, and generation
with ids/embeds.  `test_visual_sequence.py` covers the legacy MiTA tower and
fixed U assembly.  `test_qwen_vision.py` covers the dynamic Qwen tower,
packed `cu_seqlens` U assembly, and end-to-end generator forward/backward.
