"""Unified sequence U assembly for MPG.

Both the generator and the predictor read the same sequence:

    U = [visual tokens, other modality tokens, text embeddings]

The predictor never reads generator hidden states.  This module only assembles
U and the matching loss mask; it does not implement a predictor or a memory
module.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Optional, Sequence

import torch

from .generator import MPGGenerator


@dataclass
class UnifiedSequence:
    """Merged generator input and optional text-side labels."""

    inputs_embeds: torch.Tensor
    modality_mask: torch.Tensor
    labels: Optional[torch.Tensor] = None
    attention_mask: Optional[torch.Tensor] = None
    cu_seqlens: Optional[torch.Tensor] = None

    @property
    def num_tokens(self) -> int:
        return int(self.inputs_embeds.size(1))

    @property
    def num_modality_tokens(self) -> int:
        return int(self.modality_mask.sum(dim=1).max().item())

    def __getitem__(self, item):
        if self.cu_seqlens is not None:
            raise NotImplementedError(
                "packed UnifiedSequence has no batch dimension to index"
            )
        return UnifiedSequence(
            inputs_embeds=self.inputs_embeds[item],
            modality_mask=self.modality_mask[item],
            labels=None if self.labels is None else self.labels[item],
            attention_mask=(
                None if self.attention_mask is None
                else self.attention_mask[item]
            ),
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
        attention_mask=torch.ones(
            (batch, inputs_embeds.size(1)), dtype=torch.bool, device=device
        ),
    )


def merge_variable_modality_and_text(
    modality_tokens: Sequence[Sequence[torch.Tensor]],
    text_embeds: Optional[torch.Tensor] = None,
    labels: Optional[torch.Tensor] = None,
) -> UnifiedSequence:
    """Merge ragged modality prefixes into one packed sequence.

    The packed sequence follows Qwen's ``cu_seqlens`` convention: all batch
    items are concatenated without padding, and ``cu_seqlens`` stores the
    cumulative token boundaries.  The generator consumes ``cu_seqlens`` and
    runs each segment independently (KDA state/conv resets at every boundary).

    Args:
        modality_tokens: per-batch-item list of modality tensors.  Each tensor
            is ``[N_i, C]`` (no batch dimension); different items may have
            different N_i.
        text_embeds: optional ``[B, N_t, C]`` text embeddings.  Text length is
            shared across the batch; visual/modality length may differ.
        labels: optional ``[B, N_t]`` labels aligned with text_embeds.
    """
    batch = len(modality_tokens)
    if batch == 0:
        if text_embeds is None:
            raise ValueError("at least one modality or text sequence is required")
        batch = text_embeds.size(0)
        modality_tokens = [[] for _ in range(batch)]
    if text_embeds is not None:
        if text_embeds.dim() != 3 or text_embeds.size(0) != batch:
            raise ValueError("text_embeds must be [B, N_t, C]")
    if labels is not None:
        if text_embeds is None:
            raise ValueError("labels require text_embeds")
        if labels.dim() != 2 or labels.shape != (batch, text_embeds.size(1)):
            raise ValueError("labels must be [B, N_t]")

    hidden = (
        text_embeds.size(-1)
        if text_embeds is not None
        else next(
            (part.size(-1) for parts in modality_tokens for part in parts),
            None,
        )
    )
    if hidden is None:
        raise ValueError("at least one modality or text sequence is required")

    rows = []
    row_modality_lengths = []
    for item in range(batch):
        parts = list(modality_tokens[item])
        if text_embeds is not None:
            parts.append(text_embeds[item])
        if not parts:
            raise ValueError("batch item %d has no tokens" % item)
        if any(part.dim() != 2 or part.size(-1) != hidden for part in parts):
            raise ValueError("all modality/text parts must be [N, C]")
        row = torch.cat(parts, dim=0)
        rows.append(row)
        row_modality_lengths.append(
            sum(part.size(0) for part in modality_tokens[item])
        )

    device = rows[0].device
    dtype = rows[0].dtype
    # Pack all batch items back-to-back: [1, total_tokens, C].
    inputs_embeds = torch.cat(rows, dim=0).unsqueeze(0).to(
        device=device, dtype=dtype
    )
    total_tokens = inputs_embeds.size(1)
    lengths = [row.size(0) for row in rows]
    cu = [0]
    for length in lengths:
        cu.append(cu[-1] + length)
    cu_seqlens = torch.tensor(cu, dtype=torch.int32, device=device)

    modality_mask = torch.zeros(
        (1, total_tokens), dtype=torch.bool, device=device
    )
    offset = 0
    for row, mlen in zip(rows, row_modality_lengths):
        modality_mask[0, offset:offset + mlen] = True
        offset += row.size(0)

    full_labels = None
    if labels is not None:
        full_labels = torch.full(
            (1, total_tokens),
            -100,
            dtype=labels.dtype,
            device=labels.device,
        )
        offset = 0
        for item, (row, mlen) in enumerate(zip(rows, row_modality_lengths)):
            full_labels[0, offset + mlen:offset + row.size(0)] = labels[item]
            offset += row.size(0)

    return UnifiedSequence(
        inputs_embeds=inputs_embeds,
        modality_mask=modality_mask,
        labels=full_labels,
        attention_mask=None,
        cu_seqlens=cu_seqlens,
    )


class ImageTextSequenceBuilder:
    """Build U for a batch of images and text/SVG token ids.

    This is a non-Module helper: it holds references to the already-created
    generator and visual tower, so it does not duplicate their parameters.
    """

    def __init__(
        self,
        generator: MPGGenerator,
        visual_tower: Optional[Any] = None,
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
        images: Optional[Any] = None,
        input_ids: Optional[torch.Tensor] = None,
        labels: Optional[torch.Tensor] = None,
        text_embeds: Optional[torch.Tensor] = None,
        extra_modality_tokens: Optional[Sequence[torch.Tensor]] = None,
    ) -> UnifiedSequence:
        if images is not None and self.visual_tower is None:
            raise ValueError("images require a visual tower")
        if input_ids is not None and text_embeds is not None:
            raise ValueError("pass input_ids or text_embeds, not both")

        if text_embeds is None and input_ids is not None:
            text_embeds = self.generator.token_embedding(input_ids)

        # Dynamic-resolution towers (Qwen) expose encode_images and return one
        # possibly ragged token list per image.  Fixed-size MiTA returns a
        # [B, N, C] batch tensor and goes through the fixed merge helper.
        if images is not None and hasattr(self.visual_tower, "encode_images"):
            visual_lists, _ = self.visual_tower.encode_images(images)
            batch = len(visual_lists)
            if text_embeds is not None and text_embeds.size(0) != batch:
                raise ValueError("images/text batch size mismatch")
            per_item = []
            for i in range(batch):
                parts = [visual_lists[i]]
                if extra_modality_tokens:
                    for extra in extra_modality_tokens:
                        if extra.dim() != 3 or extra.size(0) != batch:
                            raise ValueError(
                                "extra modality tokens must be [B, N, C]"
                            )
                        parts.append(extra[i])
                per_item.append(parts)
            return merge_variable_modality_and_text(
                modality_tokens=per_item,
                text_embeds=text_embeds,
                labels=labels,
            )

        modality_tokens = []
        if images is not None:
            assert self.visual_tower is not None
            modality_tokens.append(self.visual_tower(images))
        if extra_modality_tokens:
            modality_tokens.extend(extra_modality_tokens)

        return merge_modality_and_text(
            modality_tokens=modality_tokens,
            text_embeds=text_embeds,
            labels=labels,
        )
