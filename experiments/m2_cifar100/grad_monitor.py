"""Lightweight gradient/update diagnostics for MPG FA training.

The monitor is read-only: it never changes gradients, parameters, RNG state, or
the optimizer.  It records sampled, aggregated summaries instead of full
gradients so the cost stays small enough to leave in a training run.
"""

from __future__ import annotations

import csv
import json
import math
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import torch


_GROUP_RULES = (
    ("fa_v", (".mlp.fa.w_v", ".mlp.fa.v_bias")),
    ("fa_qk", (".mlp.fa.w_qk_a", ".mlp.fa.w_qk_b")),
    ("fa_wh", (".mlp.fa.w_h_context",)),
    (
        "fa_readout",
        (
            ".mlp.fa.conv_readout",
            ".mlp.fa.vfield_readout.conv",
            ".mlp.fa.vfield_readout.sap",
            ".mlp.fa.w_g",
            ".mlp.fa.w_u",
            ".mlp.fa.w_down",
            ".mlp.fa.w_h",
            ".mlp.fa.w_o",
            ".mlp.fa.p",
            ".mlp.fa.readout_bias",
        ),
    ),
    ("attn", (".attn.",)),
    ("embed", ("patch_embed.", "pos_embed", "cls_token", "dist_token")),
    ("head", ("head.", "fc.")),
)
_GROUPS = tuple(g for g, _ in _GROUP_RULES) + ("other", "global")
_CSV_FIELDS = (
    "epoch",
    "step",
    "group",
    "grad_norm",
    "grad_cos",
    "grad_rel_change",
    "grad_sparsity",
    "update_norm",
    "update_ratio",
)
_ERANK_SUFFIXES = (
    "w_v",
    "w_h_context",
    "w_qk_a",
    "w_qk_b",
    "conv_readout.weight",
    "vfield_readout.conv.weight",
)


def _group_for(name: str) -> str:
    for group, needles in _GROUP_RULES:
        if any(needle in name for needle in needles):
            return group
    return "other"


def _safe_key(name: str) -> str:
    return name.replace(".", "_").replace("/", "_")


class GradMonitor:
    """Collect sampled gradient/update summaries during training.

    Args:
        model: unwrapped model (use model_without_ddp).
        output_dir: directory for ``grad_monitor.csv`` and
            ``grad_spectrum.jsonl``.
        interval: sample every N optimizer steps.  Step 0 is sampled.
    """

    def __init__(
        self,
        model: torch.nn.Module,
        output_dir: str,
        interval: int = 10,
    ):
        self.interval = max(1, int(interval))
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)
        self.csv_path = self.output_dir / "grad_monitor.csv"
        self.spectrum_path = self.output_dir / "grad_spectrum.jsonl"

        named = [(n, p) for n, p in model.named_parameters() if p.requires_grad]
        self.named = named
        self.group_params: Dict[str, List[Tuple[str, torch.nn.Parameter]]] = {
            g: [] for g in _GROUPS
        }
        for name, p in named:
            self.group_params[_group_for(name)].append((name, p))
        # "global" is an aggregate over every trainable parameter.  The group
        # lists above intentionally do not include it to avoid double counting.
        self.group_params["global"] = list(named)
        self.groups = [g for g in _GROUPS if self.group_params[g]]

        self._prev: Dict[str, torch.Tensor] = {}
        self._snapshot: Dict[str, Dict[str, torch.Tensor]] = {}
        self._records: List[Dict[str, Any]] = []
        self._csv_file = None
        self._csv_writer = None
        self._spectrum_file = None

    # ------------------------------------------------------------------
    # Sampling contract
    # ------------------------------------------------------------------
    def should_measure(self, step: int) -> bool:
        return step % self.interval == 0

    # ------------------------------------------------------------------
    # Statistics
    # ------------------------------------------------------------------
    @staticmethod
    def _flat_grad(params: Sequence[Tuple[str, torch.nn.Parameter]]):
        parts = []
        for _, p in params:
            if p.grad is not None:
                parts.append(p.grad.detach().float().reshape(-1))
        if not parts:
            return None
        return torch.cat(parts)

    @staticmethod
    def _weight_sq(params: Sequence[Tuple[str, torch.nn.Parameter]]):
        total = None
        for _, p in params:
            val = p.detach().float().pow(2).sum()
            total = val if total is None else total + val
        return total

    def snapshot_weights(self) -> None:
        """Snapshot the sampled parameters immediately before the step."""
        if not self.groups:
            return
        with torch.no_grad():
            self._snapshot = {
                group: {name: p.detach().clone() for name, p in self.group_params[group]}
                for group in self.groups
            }

    def _write_csv(self, row: Dict[str, Any]) -> None:
        if self._csv_file is None:
            self._csv_file = self.csv_path.open("w", newline="")
            self._csv_writer = csv.DictWriter(self._csv_file, fieldnames=_CSV_FIELDS)
            self._csv_writer.writeheader()
        assert self._csv_writer is not None
        self._csv_writer.writerow(row)
        self._csv_file.flush()

    def record(self, step: int, epoch: int) -> None:
        """Record one sampled step.  Call after the optimizer step."""
        with torch.no_grad():
            for group in self.groups:
                params = self.group_params[group]
                cur = self._flat_grad(params)
                if cur is None:
                    continue

                grad_norm = float(cur.norm().item())
                sparsity = float((cur.abs() < 1e-12).float().mean().item())

                prev = self._prev.get(group)
                cos: Optional[float] = None
                rel: Optional[float] = None
                if prev is not None and prev.numel() == cur.numel():
                    denom = float(prev.norm().item() * cur.norm().item()) + 1e-30
                    cos = float(torch.dot(prev, cur).item() / denom)
                    rel = float(
                        (cur - prev).norm().item()
                        / (prev.norm().item() + cur.norm().item() + 1e-30)
                    )

                snap = self._snapshot.get(group, {})
                update_sq = 0.0
                update_seen = False
                for name, p in params:
                    old = snap.get(name)
                    if old is None:
                        continue
                    update_sq += float((p.detach().float() - old).pow(2).sum().item())
                    update_seen = True
                weight_sq = self._weight_sq(params)
                weight_norm = (
                    math.sqrt(float(weight_sq.item())) if weight_sq is not None else 0.0
                )
                update_norm = math.sqrt(update_sq) if update_seen else None
                update_ratio = (
                    update_norm / weight_norm
                    if update_norm is not None and weight_norm > 0.0
                    else None
                )

                row: Dict[str, Any] = {
                    "epoch": epoch,
                    "step": step,
                    "group": group,
                    "grad_norm": grad_norm,
                    "grad_cos": cos,
                    "grad_rel_change": rel,
                    "grad_sparsity": sparsity,
                    "update_norm": update_norm,
                    "update_ratio": update_ratio,
                }
                self._records.append(row)
                self._write_csv(row)
                self._prev[group] = cur.detach().clone()

    def _spectrum(self, name: str, grad: torch.Tensor) -> Optional[Dict[str, Any]]:
        if grad.dim() != 2 or min(grad.shape) < 2:
            return None
        s = torch.linalg.svdvals(grad.float())
        energy = s.square()
        total = energy.sum()
        if float(total.item()) <= 1e-30:
            return None
        p = energy / total
        erank = float(torch.exp(-(p * (p + 1e-12).log()).sum()).item())
        return {
            "name": name,
            "epoch": None,  # filled by caller
            "erank": erank,
            "top1": float(p[0].item()),
            "rank90": int((p.cumsum(0) < 0.90).sum().item() + 1),
            "grad_norm": float(grad.norm().item()),
        }

    def flush_epoch(self, epoch: int) -> Dict[str, float]:
        """Return epoch means and write selected gradient spectra."""
        records = [r for r in self._records if r["epoch"] == epoch]
        self._records = [r for r in self._records if r["epoch"] != epoch]
        summary: Dict[str, float] = {}
        if not records:
            return summary

        for group in self.groups:
            rows = [r for r in records if r["group"] == group]
            if not rows:
                continue
            for key in (
                "grad_norm",
                "grad_cos",
                "grad_rel_change",
                "grad_sparsity",
                "update_norm",
                "update_ratio",
            ):
                vals = [float(r[key]) for r in rows if r[key] is not None]
                if vals:
                    summary[f"grad_{group}_{key}"] = sum(vals) / len(vals)

        # Gradient spectra are diagnostic snapshots, not daily metrics.
        for name, p in self.named:
            if p.grad is None:
                continue
            if not any(suffix in name for suffix in _ERANK_SUFFIXES):
                continue
            if p.grad.dim() != 2:
                continue
            spec = self._spectrum(name, p.grad.detach())
            if spec is None:
                continue
            spec["epoch"] = epoch
            if self._spectrum_file is None:
                self._spectrum_file = self.spectrum_path.open("w")
            self._spectrum_file.write(json.dumps(spec) + "\n")
            self._spectrum_file.flush()
            safe = _safe_key(name)
            summary[f"grad_erank_{safe}"] = float(spec["erank"])
            summary[f"grad_top1_{safe}"] = float(spec["top1"])

        return summary

    def close(self) -> None:
        if self._csv_file is not None:
            self._csv_file.close()
            self._csv_file = None
            self._csv_writer = None
        if self._spectrum_file is not None:
            self._spectrum_file.close()
            self._spectrum_file = None
