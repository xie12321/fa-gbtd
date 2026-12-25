# MPG — Feature Attention (FA)

This repository hosts **Feature Attention (FA)**, a per-token `C -> C` operator
intended as an FFN replacement, and its current concrete form
**FA-GBTD** (Grouped Block-Term Decomposition).  The repository is a research
preview; the full MPG architecture is still under development.

This repository is the cleaned release for the current **FA-GBTD** operator.
The older FA-MiTA / GBCT / CP development code and notes are not part of this
release.  The consolidated FA-GBTD notes are in [`FA_GBTD.md`](FA_GBTD.md).

## MPG generator v0

The decoder-only MPG generator is now implemented under `src/mpg/models/`:
13 layers (`9 KDA + 4 Gated MLA`), every FFN is FA-GBTD, NoPE, standard
single-stream residual.  Validation and formal presets are ~47M and ~493M
parameters with tied embeddings.  The dynamic-resolution Qwen3.5-style visual
tower and the `U = [visual tokens, text embeddings]` assembly interface
(including Qwen-style packed sequences with `cu_seqlens`) are also available.
See [`GENERATOR.md`](GENERATOR.md) for the architecture, configuration table,
and tests.

## Current result

CIFAR-100, 12-block DeiT-tiny with MiTA attention, 300 epochs, seed 0:

| model | params | Acc@1 | Acc@5 | test loss | time |
|---|---:|---:|---:|---:|---:|
| **FA-GBTD best** (`pre512, n=4, w=256, B=6, r=17`) | 6,622,660 | **70.190** | **90.080** | **1.336** | 5:56:04 |
| FA-GBTD `pre768 w192 r16` | 7,151,908 | 69.270 | 89.300 | 1.359 | 5:23:23 |
| SwiGLU h768 | 7,138,084 | 68.040 | 88.480 | 1.400 | 4:18:42 |
| DeiT MLP h768 (original) | 5,380,132 | 69.270 | 89.690 | 1.357 | 4:07:04 |

The 300 epoch run is single-seed.  See `FA_GBTD.md` for the current
limitations and the list of experiments still needed for a preprint.

## Model artifact

The web-ready model-only checkpoint is in
[`artifacts/fa_gbtd_300ep/`](artifacts/fa_gbtd_300ep/):

- `model.pt` — fp32 state dict, 26.55 MB (tracked in this repository)
- `config.json` — exact model/transform configuration
- `class_names.json` — CIFAR-100 fine class names
- `metrics.json` — official training metrics and post-export re-evaluation
- `README.md` — model card
- `SHA256SUMS`

## Local inference web

The demo is a local-only stdlib HTTP server (no Flask/Gradio/network service).
It needs a CUDA GPU because the training backbone uses MiTA attention with
FlashAttention; the GBTD FFN uses the PyTorch reference path
(`btd_kernel=False`).

```bash
/home/xie/anaconda3/envs/mita/bin/python web/fa_gbtd/app.py \
  --artifact artifacts/fa_gbtd_300ep \
  --device cuda --host 127.0.0.1 --port 7860
```

Open <http://127.0.0.1:7860>.  It supports image upload, Top-5 probabilities,
a random CIFAR-100 test-image button, and a model card.  See
[`web/fa_gbtd/README.md`](web/fa_gbtd/README.md) for API checks and caveats.

## Current FA-GBTD form

For a token `x in R^C`:

```text
y = GELU(x W_pre + b_pre)                    in R^{d_ff}
h_i = GELU(y_i A_i + b_i)                    i=1..n
a_{i,b} = h_i P_b,  c_b = x V_b
u_{i,b,d} = sum_{p,q} G_{i,b,p,q,d} a_{i,b,p} c_{b,q}
z_i = sum_b u_{i,b} Q_b
y_out = [z_1; ...; z_n]
```

`P_b, V_b, Q_b` are shared across groups; `G_{i,b}` is a dense
`r_P x r_V x r_Q` core per group and block.  The transformer block adds the
result residually after LayerNorm.  No routing/top-k is used.  Current best
configuration: `C=192`, `d_ff=512`, `n=4`, `w=256`, `B=6`, `r=(17,17,17)`,
`ctx_dim=192`, `shared_vpq=True`, `core_init=diag`, `out_bias=False`.

## Environment

The local `mita` environment used for the 300 epoch run has
Python 3.8, PyTorch 2.0.1+cu118, torchvision 0.15.2, timm 0.4.12,
einops 0.8.1, Pillow 10.4.0, flash-attn 2.6.3, CUDA 11.8 and Triton 2.1.0.

Install the minimal runtime dependencies with:

```bash
pip install -r requirements.txt
```

`flash-attn` must match the local CUDA/PyTorch build; CPU-only inference is
not supported by the current MiTA attention path.

## Training

The current 300ep GBTD-vs-SwiGLU recipe is in
[`experiments/m2_cifar100/run_gbtd_pre512_w256_b6_r17_vs_swiglu_h768_300ep_seed0.sh`](experiments/m2_cifar100/run_gbtd_pre512_w256_b6_r17_vs_swiglu_h768_300ep_seed0.sh).
It uses the vendored MiTA-DeiT training backend and the local CIFAR-100 data
directory (`CIFAR100_DATA`, default `~/data/cifar100`).

## Repository layout

```text
FA_GBTD.md                 consolidated FA-GBTD notes and open questions
artifacts/fa_gbtd_300ep/   exported 300ep model package (including weights)
web/fa_gbtd/               local inference web and model loader
src/mpg/ops/gbtd.py        GroupedBTDContext reference implementation
src/mpg/ops/gbtd_kernel.py Triton kernels for the BTD contraction
experiments/m2_cifar100/   current FFN adapter, training script, MiTA backend
tests/                     tests for the current operator and kernels
```

## License

The original code and documentation in this repository are released under
the [MIT License](LICENSE).  Vendored third-party components retain their own
licenses; see [`THIRD_PARTY_NOTICES.md`](THIRD_PARTY_NOTICES.md).  In
particular, MiTA-DeiT is from the MIT-licensed MiTA project and is adapted from
Apache-2.0 DeiT; FlashAttention Triton reference is BSD-3-Clause.
