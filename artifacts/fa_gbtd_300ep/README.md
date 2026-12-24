---
license: mit
library_name: pytorch
tags:
- vision
- image-classification
- cifar100
- feature-attention
- gbtd
datasets:
- cifar100
metrics:
- accuracy
---

# FA-GBTD 300ep best — model card

## Identity

- **Name:** FA-GBTD (Feature Attention, Grouped Block-Term Decomposition form)
- **Run:** `gbtd_pre512_ctx192_n4_w256_b6_shared_diag_r17x17x17_300ep_seed0`
- **Source checkpoint:** `experiments/m2_cifar100/runs/gbtd_pre512_ctx192_n4_w256_b6_shared_diag_r17x17x17_300ep_seed0/checkpoint.pth`
- **Artifact:** model-only fp32 state dict (`model.pt`, 26.55 MB), no optimizer or EMA
- **Params:** 6,622,660

## Architecture

`C=192`, `d_ff=512`, `n=4`, `w=256`, `B=6`, `r=(17,17,17)`,
`ctx_dim=192`, `shared_vpq=True`, `core_init=diag`; GBTD replaces each
Transformer FFN. Input: RGB 32x32, CIFAR-100 fine labels (100 classes).

Per token, `y=GELU(xW_pre+b_pre)`, split into `n` groups,
`h_i=GELU(y_i A_i+b_i)`, and each group/block applies a shared low-rank
factor pair plus a dense `r_P x r_V x r_Q` core; block outputs are summed and
group outputs are concatenated. See `config.json` for the exact model args.

## Metrics

Official training log (CIFAR-100 test, 10,000 images):

| Acc@1 | Acc@5 | test loss | epochs | seed | training time |
|---:|---:|---:|---:|---:|---:|
| 70.190 | 90.080 | 1.336 | 300 | 0 | 5:56:04 |

Artifact re-evaluation after export (same checkpoint/transform):

- Acc@1 **70.210%**
- Acc@5 **90.080%**
- test loss **1.3368**
- n = 10,000; batch 128; CIFAR-100 test split.

The small `0.02pp` Acc@1 difference (2 images) is recorded as-is; the official
training log and the artifact re-eval are both kept in `metrics.json`.

## Preprocessing

- CIFAR-100 test images are 32x32; eval transform is `ToTensor` +
  `Normalize(mean=(0.5071,0.4867,0.4408), std=(0.2675,0.2565,0.2761))`; no
  resize/crop is applied to 32x32 CIFAR images.
- For arbitrary uploads the demo converts to RGB, applies EXIF transpose and
  center-fits to 32x32 with `ImageOps.fit` before the same normalize step.
- Arbitrary photos are out-of-distribution and are forced into the 100
  CIFAR-100 classes. This is not an open-world object detector.

## Runtime notes

- The trained backbone uses MiTA attention with FlashAttention; single-image
  inference requires CUDA fp16/bf16. The GBTD FFN itself runs with the PyTorch
  reference path (`btd_kernel=False`) in the demo, avoiding Triton/CUDA-kernel
  dependency inside the FFN.
- State dict is kernel-independent; switching `btd_kernel` does not change the
  learned parameters.

## Limitations

Single seed, CIFAR-100 only, 12-block C=192 backbone. Acc@1/Acc@5 above are
CIFAR-100 test metrics; they are not a general-purpose recognition benchmark.
For a paper preprint, multi-seed, equal-parameter/FLOPs baselines, ablations,
and an external dataset are still needed.
