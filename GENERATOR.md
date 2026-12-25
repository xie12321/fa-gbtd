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

## Code layout

- `src/mpg/models/config.py` — config dataclasses and the two presets.
- `src/mpg/models/kda.py` — KDA and causal depthwise short convolution.
- `src/mpg/models/mla.py` — Gated MLA, low-rank KV latent, no position code.
- `src/mpg/models/ffn.py` — FA-GBTD FFN adapter.
- `src/mpg/models/generator.py` — `MPGDecoderLayer`, `MPGGenerator`, caches,
  generation, loss.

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
```

The test checks the 13-layer pattern, both parameter budgets, forward and
backward, multimodal `inputs_embeds`, cache parity between full forward and
token-by-token `forward_step` for KDA+GatedMLA, and generation with ids/embeds.
