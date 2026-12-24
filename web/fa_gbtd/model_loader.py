"""Minimal, dependency-light loader and inference helpers for FA-GBTD demos.

The artifact is a model-only state dict plus a JSON configuration.  This module
never imports the training entrypoint and does not need CUDA: the reference
PyTorch GBTD path is used for the web demo by default (btd_kernel=False).
"""

from __future__ import annotations

import json
import os
import sys
from pathlib import Path
from types import SimpleNamespace

import torch
from PIL import Image, ImageOps
from torchvision import transforms

ROOT = Path(__file__).resolve().parents[2]
# Repository-local imports; these are the same modules used for training.
for p in (
    ROOT / "src",
    ROOT / "experiments" / "m2_cifar100",
    ROOT / "experiments" / "m2_cifar100" / "vendor" / "MiTA-DeiT",
):
    s = str(p)
    if s not in sys.path:
        sys.path.insert(0, s)

from timm.models import create_model  # noqa: E402
from mita import MiTA_Attention  # noqa: E402
from fa_ffn import GBTDFFN, SwiGLUFFN  # noqa: E402
import models  # noqa: E402,F401  (registers deit_tiny_patch4_32)

CIFAR100_MEAN = (0.5071, 0.4867, 0.4408)
CIFAR100_STD = (0.2675, 0.2565, 0.2761)


def build_model(args):
    """Build the model from training-style argparse/SimpleNamespace values."""
    model = create_model(
        args.model,
        pretrained=False,
        num_classes=args.nb_classes,
        drop_rate=args.drop,
        drop_path_rate=args.drop_path,
        drop_block_rate=None,
        mlp_ratio=args.mlp_ratio,
        img_size=args.input_size,
    )
    for bi, block in enumerate(model.blocks):
        attn = block.attn
        block.attn = MiTA_Attention(
            dim=attn.qkv.in_features,
            num_heads=attn.num_heads,
            qkv_bias=attn.qkv.bias is not None,
            proj_drop=attn.proj_drop.p,
            pool_size=args.pool_size,
            kv_topk=args.kv_topk,
        )
        if args.ffn == "gbtd":
            block.mlp = GBTDFFN(
                dim=block.mlp.fc1.in_features,
                num_blocks=args.gbct_blocks,
                btd_blocks=args.gbtd_blocks,
                btd_ranks=args.gbtd_ranks,
                act=args.gbct_act,
                mlp_layers=args.gbct_mlp_layers,
                mlp_hidden=args.gbct_mlp_hidden or None,
                mlp_width=args.gbct_mlp_width or None,
                post_sum_linear=args.gbct_post_sum_linear,
                vector_gate=args.gbct_vector_gate,
                shared_vpq=args.gbtd_shared_vpq,
                xv_act=args.gbct_xv_activation,
                xv_proj_dim=args.gbct_xv_proj_dim or None,
                core_init=args.gbtd_core_init,
                core_seed=(
                    args.seed * 1000 + bi
                    if args.gbtd_core_init in ("normal", "orth_tucker")
                    else None
                ),
                btd_kernel=args.gbtd_kernel,
                pre_dim=args.gbtd_pre_dim or None,
                out_bias=args.gbtd_out_bias,
            )
        elif args.ffn == "swiglu":
            block.mlp = SwiGLUFFN(
                dim=block.mlp.fc1.in_features,
                hidden_dim=args.swiglu_hidden or None,
                bias=args.swiglu_bias,
            )
    return model


def load_artifact(artifact_dir, device=None, use_kernel=False):
    """Load a model-only artifact; returns (model, config, class_names)."""
    artifact_dir = Path(artifact_dir)
    config = json.loads((artifact_dir / "config.json").read_text())
    class_names = json.loads((artifact_dir / "class_names.json").read_text())

    args = SimpleNamespace(**config["model_args"])
    # The exported state dict is kernel-independent.  Disable the CUDA-only
    # fused kernel for portable inference unless explicitly requested.
    args.gbtd_kernel = bool(use_kernel)
    model = build_model(args)
    state = torch.load(artifact_dir / "model.pt", map_location="cpu")
    model.load_state_dict(state, strict=True)

    if device is None:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    else:
        device = torch.device(device)
    model.to(device).eval()
    return model, config, class_names


def preprocess_image(image):
    """Match the CIFAR-100 eval transform; arbitrary images are center-fit.

    The training eval transform for input_size=32 is ToTensor + Normalize only
    (no resize/crop).  For arbitrary photos we first fit to the 32x32 input;
    a 32x32 CIFAR image is left untouched.
    """
    image = ImageOps.exif_transpose(image).convert("RGB")
    if image.size != (32, 32):
        resample = getattr(Image, "Resampling", Image).LANCZOS
        image = ImageOps.fit(image, (32, 32), method=resample)
    to_tensor = transforms.ToTensor()
    normalize = transforms.Normalize(CIFAR100_MEAN, CIFAR100_STD)
    x = normalize(to_tensor(image)).unsqueeze(0)
    return image, x


@torch.no_grad()
def predict(model, class_names, image, topk=5, device="cpu"):
    processed, x = preprocess_image(image)
    x = x.to(device)
    # MiTA attention uses FlashAttention in the training backbone; it requires
    # fp16/bf16 on CUDA.  The GBTD FFN itself runs in the reference path.
    with torch.cuda.amp.autocast(enabled=(torch.device(device).type == "cuda")):
        logits = model(x)
    probs = torch.softmax(logits.float(), dim=-1)[0]
    vals, idx = probs.topk(min(int(topk), probs.numel()))
    return {
        "processed": processed,
        "topk": [
            {
                "rank": int(r + 1),
                "index": int(i),
                "label": class_names[int(i)],
                "prob": float(v),
            }
            for r, (v, i) in enumerate(zip(vals.cpu(), idx.cpu()))
        ],
    }


def load_image_bytes(raw_bytes):
    import io

    return Image.open(io.BytesIO(raw_bytes))
