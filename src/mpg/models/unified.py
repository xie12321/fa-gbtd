"""Unified sequence U assembly for MPG.

Both the generator and the predictor read the same sequence:

    U = [visual tokens, other modality tokens, text embeddings]

The predictor never reads generator hidden states.  This module only assembles
U and the matching loss mask; it does not implement a predictor or a memory
module.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional, Sequence

import torch

from .generator import MPGGenerator
from .visual import MPGVisualTower


@dataclass
class UnifiedSequence:
    """Merged generator input and optional text-side labels."""

    inputs_embeds: torch.Tensor
    modality_mask: torch.Tensor
    labels: Optional[torch.Tensor] = None

    @property
    def num_tokens(self) -> int:
        return int(self.inputs_embeds.size(1))

    @property
    def num_modality_tokens(self) -> int:
        return int(self.modality_mask.sum(dim=1).max().item())

    def __getitem__(self, item):
        return UnifiedSequence(
            inputs_embeds=self.inputs_embeds[item],
            modality_mask=self.modality_mask[item],
            labels=None if self.labels is None else self.labels[item],
        )


def merge_modality_and_text(
    modality_tokens: Sequence[torch.Tensor],
    text_embeds: Optional[torch.Tensor],
    labels: Optional[torch.Tensor] = None,
) -> UnifiedSequence:
    """Concatenate modality prefixes and text embeddings into U.

    Args:
        modality_tokens: one or more tensors shaped [B, N_i, C].  Their order
            defines the prefix order.
        text_embeds: [B, N_t, C] text token embeddings, or None for a
            modality-only sequence.
        labels: optional [B, N_t] labels aligned with text_embeds.  Labels for
            the modality prefix are filled with -100 (cross-entropy ignore).
    """
    modality_parts = [t for t in modality_tokens if t is not None]
    if not modality_parts and text_embeds is None:
        raise ValueError("at least one modality or text sequence is required")

    parts = list(modality_parts)
    if text_embeds is not None:
        parts.append(text_embeds)
    if parts[0].dim() != 3:
        raise ValueError("all sequence tensors must be [B, N, C]")
    batch, hidden = parts[0].shape[0], parts[0].shape[-1]
    for part in parts[1:]:
        if part.dim() != 3:
            raise ValueError("all sequence tensors must be [B, N, C]")
        if part.shape[0] != batch or part.shape[-1] != hidden:
            raise ValueError(
                "batch/hidden mismatch: expected (%d, *, %d), got %s"
                % (batch, hidden, tuple(part.shape))
            )

    inputs_embeds = torch.cat(parts, dim=1)
    batch = inputs_embeds.size(0)
    device = inputs_embeds.device
    modality_lengths = [int(part.size(1)) for part in modality_parts]
    text_length = 0 if text_embeds is None else int(text_embeds.size(1))

    mask_parts = []
    for length in modality_lengths:
        mask_parts.append(
            torch.ones((batch, length), dtype=torch.bool, device=device)
        )
    if text_embeds is not None:
        mask_parts.append(
            torch.zeros((batch, text_length), dtype=torch.bool, device=device)
        )
    modality_mask = (
        torch.cat(mask_parts, dim=1)
        if mask_parts
        else torch.zeros((batch, 0), dtype=torch.bool, device=device)
    )

    full_labels = None
    if labels is not None:
        if text_embeds is None:
            raise ValueError("labels require text_embeds")
        if labels.dim() != 2 or labels.shape != (batch, text_length):
            raise ValueError(
                "labels must be [B, N_text] = (%d, %d), got %s"
                % (batch, text_length, tuple(labels.shape))
            )
        prefix = torch.full(
            (batch, sum(modality_lengths)),
            -100,
            dtype=labels.dtype,
            device=labels.device,
        )
        full_labels = torch.cat((prefix, labels), dim=1)

    return UnifiedSequence(
        inputs_embeds=inputs_embeds,
        modality_mask=modality_mask,
        labels=full_labels,
    )


class ImageTextSequenceBuilder:
    """Build U for a batch of images and text/SVG token ids.

    This is a non-Module helper: it holds references to the already-created
    generator and visual tower, so it does not duplicate their parameters.
    """

    def __init__(
        self,
        generator: MPGGenerator,
        visual_tower: Optional[MPGVisualTower] = None,
    ) -> None:
        self.generator = generator
        self.visual_tower = visual_tower
        if visual_tower is not None:
            if (
                visual_tower.config.out_hidden_size
                != generator.config.hidden_size
            ):
                raise ValueError(
                    "visual out_hidden_size %d != generator hidden_size %d"
                    % (
                        visual_tower.config.out_hidden_size,
                        generator.config.hidden_size,
                    )
                )

    def build(
        self,
        images: Optional[torch.Tensor] = None,
        input_ids: Optional[torch.Tensor] = None,
        labels: Optional[torch.Tensor] = None,
        text_embeds: Optional[torch.Tensor] = None,
        extra_modality_tokens: Optional[Sequence[torch.Tensor]] = None,
    ) -> UnifiedSequence:
        if images is not None and self.visual_tower is None:
            raise ValueError("images require a visual tower")
        if input_ids is not None and text_embeds is not None:
            raise ValueError("pass input_ids or text_embeds, not both")

        modality_tokens = []
        if images is not None:
            assert self.visual_tower is not None
            modality_tokens.append(self.visual_tower(images))
        if extra_modality_tokens:
            modality_tokens.extend(extra_modality_tokens)

        if text_embeds is None and input_ids is not None:
            text_embeds = self.generator.token_embedding(input_ids)
        return merge_modality_and_text(
            modality_tokens=modality_tokens,
            text_embeds=text_embeds,
            labels=labels,
        )
