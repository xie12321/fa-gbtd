"""Export the 300-epoch FA-GBTD checkpoint into a small, web-ready artifact.

Usage (from the repository root):
    /home/xie/anaconda3/envs/mita/bin/python web/fa_gbtd/export_artifact.py
"""

from __future__ import annotations

import hashlib
import json
import os
import re
import sys
import time
from pathlib import Path
from types import SimpleNamespace

import torch
from torch.utils.data import DataLoader
from torchvision import datasets as tvd

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(HERE))

from model_loader import build_model, CIFAR100_MEAN, CIFAR100_STD  # noqa: E402

SOURCE = ROOT / "experiments/m2_cifar100/runs/gbtd_pre512_ctx192_n4_w256_b6_shared_diag_r17x17x17_300ep_seed0/checkpoint.pth"
OUT = ROOT / "artifacts/fa_gbtd_300ep"

# The official values printed by the training run.
OFFICIAL = {
    "acc1": 70.190,
    "acc5": 90.080,
    "loss": 1.336,
    "training_time": "5:56:04",
    "params": 6622660,
    "epochs": 300,
    "seed": 0,
}


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


@torch.no_grad()
def evaluate(model, args, device):
    # Build the exact eval transform used by the trained model.
    from datasets import build_transform

    ds = tvd.CIFAR100(
        args.data_path,
        train=False,
        transform=build_transform(False, args),
        download=False,
    )
    dl = DataLoader(ds, batch_size=128, shuffle=False, num_workers=2, pin_memory=True)
    model.eval()
    top1 = top5 = n = 0
    loss_sum = 0.0
    for x, y in dl:
        x = x.to(device)
        y = y.to(device)
        with torch.cuda.amp.autocast(enabled=(device.type == "cuda")):
            z = model(x)
            loss = torch.nn.functional.cross_entropy(z, y)
        top1 += int(z.argmax(1).eq(y).sum().item())
        _, idx = z.topk(5, dim=1)
        top5 += int(idx.eq(y[:, None]).any(1).sum().item())
        loss_sum += float(loss.item()) * y.numel()
        n += y.numel()
    return {
        "acc1": 100.0 * top1 / n,
        "acc5": 100.0 * top5 / n,
        "loss": loss_sum / n,
        "n": n,
        "split": "CIFAR-100 test",
    }


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    ck = torch.load(SOURCE, map_location="cpu")
    args = ck["args"]
    model = build_model(args)
    model.load_state_dict(ck["model"], strict=True)
    torch.save(model.state_dict(), OUT / "model.pt")

    # Reload the exported model and verify it can be instantiated/loaded cleanly.
    state = torch.load(OUT / "model.pt", map_location="cpu")
    model.load_state_dict(state, strict=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model.to(device).eval()
    t0 = time.time()
    ev = evaluate(model, args, device)
    ev["seconds"] = time.time() - t0
    ev["device"] = str(device)
    model.to("cpu")

    class_names = tvd.CIFAR100(args.data_path, train=False, download=False).classes
    (OUT / "class_names.json").write_text(json.dumps(class_names, indent=2))

    model_args = {
        k: getattr(args, k)
        for k in [
            "model", "nb_classes", "drop", "drop_path", "mlp_ratio", "input_size",
            "pool_size", "kv_topk", "ffn", "gbct_blocks", "gbtd_blocks",
            "gbtd_ranks", "gbct_act", "gbct_mlp_layers", "gbct_mlp_hidden",
            "gbct_mlp_width", "gbct_post_sum_linear", "gbct_vector_gate",
            "gbtd_shared_vpq", "gbct_xv_activation", "gbct_xv_proj_dim",
            "gbtd_core_init", "gbtd_kernel", "gbtd_pre_dim", "gbtd_out_bias",
            "swiglu_hidden", "swiglu_bias", "seed",
        ]
    }
    if isinstance(model_args.get("gbtd_ranks"), tuple):
        model_args["gbtd_ranks"] = list(model_args["gbtd_ranks"])
    metrics = {
        "official_training_log": OFFICIAL,
        "artifact_reeval": ev,
        "source": {
            "checkpoint": str(SOURCE.relative_to(ROOT)),
            "checkpoint_sha256": sha256(SOURCE),
            "model_sha256": sha256(OUT / "model.pt"),
            "params": int(sum(p.numel() for p in model.parameters())),
        },
    }
    config = {
        "name": "FA-GBTD 300ep best",
        "short_name": "FA-GBTD",
        "model_args": model_args,
        "preprocess": {
            "input_size": 32,
            "eval_transform": "ToTensor + Normalize (CIFAR-100 mean/std; no resize/crop for 32x32 CIFAR)",
            "arbitrary_image": "RGB, EXIF transpose, ImageOps.fit center-fit to 32x32, then ToTensor + Normalize",
            "mean": list(CIFAR100_MEAN),
            "std": list(CIFAR100_STD),
        },
        "metrics": metrics,
        "notes": [
            "Model-only state dict; optimizer/EMA not included.",
            "Trained/evaluated on CIFAR-100 fine labels (100 classes), 32x32 pixels.",
            "Arbitrary uploads are out-of-distribution and are forced into these 100 classes.",
        ],
    }
    (OUT / "config.json").write_text(json.dumps(config, indent=2))
    (OUT / "metrics.json").write_text(json.dumps(metrics, indent=2))
    print(json.dumps({"artifact": str(OUT), "params": metrics["source"]["params"],
                      "official": OFFICIAL, "reeval": ev}, indent=2))
    print("model_size_MB", round(os.path.getsize(OUT / "model.pt") / 1e6, 2))


if __name__ == "__main__":
    main()
