# FA-GBTD: consolidated notes for the preprint

Status: working note, 2026-12-24.  This file freezes the current FA-GBTD v1
information; it is not the final paper.  The raw training logs were kept
locally under `experiments/m2_cifar100/runs/` and are not included in this
cleaned release.

## 1. Naming

- **FA: Feature Attention** — the operator family / main name.
- **GBTD: Grouped Block-Term Decomposition** — the current concrete form of FA.
  (The older code docstring says "Grouped Bilinear Tensor Decomposition"; unify
  the expansion before submission.  Tensor-decomposition literature usually
  uses BTD = Block-Term Decomposition.)
- Paper usage: **FA (GBTD)** on first mention, then **FA-GBTD**.

Historical naming conflict: an earlier project FA reference had a fixed
`D=8` value/attention bottleneck; `GBCT.md` says "GBCT is not Feature
Attention".  If FA is the main name now, explicitly document the old FA as a
historical variant and do not silently redefine it.  Also check related-work
usage of "feature attention" before submission.

## 2. Current operator

For a token `x in R^C` (`C=192`):

```text
y = GELU(x W_pre + b_pre)                    in R^{d_ff}
y = [y_1; ...; y_n]
h_i = GELU(y_i A_i + b_i)                    in R^w, i=1..n

a_{i,b} = h_i P_b                             P_b in R^{w x r_P}
c_b     = x V_b                               V_b in R^{C x r_V}

u_{i,b,d} = sum_{p,q} G_{i,b,p,q,d} a_{i,b,p} c_{b,q}
z_i = sum_b u_{i,b} Q_b                       Q_b in R^{r_Q x d_o}
y_out = [z_1; ...; z_n]
```

where `d_o=C/n`, `n=4`, `d_o=48`; `P_b,V_b,Q_b` are shared across groups;
`G_{i,b}` is per group and per block.  This is a sum over BTD blocks and a
concatenation (direct sum) over groups, not a routing/top-k operation.

Transformer placement:

```text
x <- x + DropPath(FA_GBTD(LN(x)))
```

For the actual `pre_dim` path, `V_b` sees the original normalized `x`
(`ctx_dim=C=192`), while the nonlinear `h_i` sees `y_i` from the full-x pre
projection.  No output bias in the current best model.

## 3. Current best configuration

`pre512 + ctx192, n=4, w=256, B=6, r=(17,17,17)`

| item | value |
|---|---:|
| `C` | 192 |
| `d_ff` | 512 |
| `n` groups | 4 |
| per-group pre width | 128 |
| `w` | 256 |
| `B` (BTD blocks) | 6 |
| ranks | (17,17,17) |
| `ctx_dim` | 192 |
| shared P/V/Q | True |
| core init | diag |
| kernel | btd_kernel=True during training |
| out_bias | False |
| params/layer | 399,416 |
| total params | 6,622,660 |

Per-layer split: pre 98,816; local MLP 132,096; P/V/Q 50,592; core 117,912.
Backbone (excluding the 12 FFNs): 1,829,668.

Parameter formula for the shared-VPQ GBTD path:

```text
P_layer = (C*d_ff + d_ff) + n*(d_ff/n*w + w)
          + B*(w*r_P + C*r_V + r_Q*d_o + n*r_P*r_V*r_Q)
```

## 4. Main results

### 300 epoch, seed 0, CIFAR-100 test

| model | params | Acc@1 | Acc@5 | test loss | time |
|---|---:|---:|---:|---:|---:|
| **FA-GBTD best** | 6,622,660 | **70.190** | **90.080** | **1.336** | 5:56:04 |
| FA-GBTD pre768 w192 r(16,17,16) | 7,151,908 | 69.270 | 89.300 | 1.359 | 5:23:23 |
| SwiGLU h768 | 7,138,084 | 68.040 | 88.480 | 1.400 | 4:18:42 |
| DeiT MLP h768 (original) | 5,380,132 | 69.270 | 89.690 | 1.357 | 4:07:04 |

The best FA-GBTD beats the original DeiT MLP baseline by +0.92pp Acc@1 and
+0.39pp Acc@5, with 1.242M (+23.1%) more parameters and 44% longer training.
The parameter-matched FA-GBTD arm beats SwiGLU h768 by +1.23pp Acc@1 with
+0.19% parameters.  The smaller best FA-GBTD beats SwiGLU by +2.15pp Acc@1
with 7.2% fewer parameters, but takes longer to train.  Single seed; the
SwiGLU baseline is weaker than the original MLP, so report both comparisons.

### Earlier budgets

- 30ep: FA-GBTD best `46.080/77.120/2.209`; SwiGLU h768 `45.250/76.730/2.234`.
- 100ep: old GBTD `63.160/88.360/1.508`; SwiGLU h512 `62.930/87.550/1.525`;
  pre384 w128 `62.680/87.820/1.547`.  These 100ep arms are older configs;
  current best has not been run for 100ep.

### 30ep observations

- `w=48 -> 96 -> 128 -> 256` improves monotonically in test accuracy.
- Increasing only `d_ff` (`pre768 w128`) did not help; increasing `w` helped.
- `B=7/8` did not beat `B=6`; `B=7, r_Q=17` (`45.040`) did not recover the
  original `B=6` result; B increase itself was not beneficial at 30ep.
- `out_bias` (`44.660` vs `44.730` without) gave no gain in the full
  Transformer.
- Weight analysis at 30ep showed the learned FFN is distributed and structured,
  but these 30ep ablations are not all at 300ep.

## 5. What the 300ep weights say

- P/V/Q normalized effective ranks: `0.886/0.897/0.875` (near their rank-17
  ceiling); pre `0.351` of 192; local MLP `0.300` of 128.
- Long training changes the core substantially: 30ep diagonal energy `68.4%`,
  then 300ep only `2.13%`; 300ep core kurtosis `3.15` (dense, nearly Gaussian),
  `99.98%` entries > `1e-5`.
- 300ep core mode effective ranks: `12.2 / 14.0 / 13.6` out of 17; each
  output-slice 17x17 bilinear matrix effective rank ~`6.83`.
- 4 groups and 6 blocks have nearly equal core energy (CV `2.5%` / `1.2%`) but
  their flattened core cosines are ~`0.017` (near-orthogonal, not copies).
- Core is denser in middle/late layers than in block 0.  Diagonal structure is
  **not** retained; do not attribute generalization to a persistent diagonal
  prior.
- Final-stage Adam gradient proxy SNR: FA-GBTD groups ~`0.234-0.240`, SwiGLU
  gate/up/down ~`0.214-0.222`; GBTD is slightly more uniform.  This is only an
  optimizer-state proxy, not a per-sample noise or causality proof.
- 300ep learned functions differ: FA-GBTD best vs SwiGLU h768 test prediction
  agreement `73.7%`, logit correlation `0.76`, feature linear CKA `0.52`;
  best vs pre768 agreement `75.5%`.  They are not the same learned function.

## 6. Theory state

- Original single-layer GBTD (without the full-x pre projection) is not a
  dense function class: with local `h_i(x_i)` and `c_b=xV_b`, fixed other
  groups enter affinely; it cannot realize general cross-group interactions
  such as `sin(x_1 x_2)`.
- The preprojection + GBTD structure family has an informal density argument
  in the width/capacity limit: `h_i(y_i)` can approximate arbitrary `phi(x)` and
  matrix function `M(x)`; without `out_bias`, `F(0)=0` is a constant-term gap.
- This is not yet a paper-ready theorem.  Must specify exactly which widths and
  ranks tend to infinity, activation assumptions, single vs multi-layer, and how
  attention is included.  Current fixed configuration (512/48/6/17) is not
  itself a dense family.  Function-class density is not a generalization proof.

## 7. Missing before a preprint

Priority P0:

1. Multi-seed 300ep (at least 3 seeds) for best, pre768 w192, SwiGLU h768.
2. Equal-parameter and equal-FLOPs comparison; report training time, inference
   latency, memory.  Current GBTD is slower to train, so state the tradeoff.
3. Matched-budget structural ablations at 300ep: shared_vpq, preprojection,
   V on x vs pre, local MLP, w/d_ff, B/r, core init/frozen, out_bias.
4. One external dataset/backbone (TinyImageNet/ImageNet-100 or larger ViT).
5. Formal theory with explicit limit conditions and comparison to SwiGLU/GEGLU.
6. If claiming denoising/noise suppression: label-noise experiments
   (for example 20%/40% symmetric label noise) with clean-test evaluation.

P1:

- 100ep for current best (complete 30/100/300 curve).
- More FFN baselines: GEGLU, ReGLU, SwiGLU h512/h768 (plain MLP 4C done).
- 300ep re-check of w/d_ff scaling (best was selected at 30ep).
- Calibration (ECE), perturbation robustness, margin, error-overlap analysis.
- End-to-end inference/kernel benchmarks and reference-vs-kernel equality.
- Initialization/lr sensitivity (double GELU chain, P/V/Q init, core init).
- MPG integration: FA-GBTD is currently tested only as an FFN replacement in
  the DeiT-tiny/MiTA backbone; joint MPG architecture training is a separate
  next stage.

## 8. Artifacts

- `artifacts/fa_gbtd_300ep/` — model-only 300ep checkpoint, config, class names,
  metrics, model card, SHA256SUMS.
- `web/fa_gbtd/` — local inference web (stdlib server), model loader, export
  script, README.
- The historical GBCT/CP/BTD notes are not included in this cleaned release;
  this file is the current FA-GBTD reference.
