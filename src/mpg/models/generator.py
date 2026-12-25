"""MPG generator: decoder-only causal LLM with KDA/MLA token mixing.

Architecture:
    13 layers = (3 KDA + 1 Gated MLA) * 3 + 1 Gated MLA
    every FFN = FA-GBTD
    NoPE
    standard single-stream residual
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F

from .config import GeneratorConfig
from .ffn import FAGBTD
from .kda import KimiDeltaAttention, RMSNorm
from .mla import GatedMLA


@dataclass
class CausalLMOutput:
    logits: torch.Tensor
    loss: torch.Tensor | None = None


class MPGDecoderLayer(nn.Module):
    def __init__(self, config: GeneratorConfig, layer_index: int) -> None:
        super().__init__()
        self.layer_index = layer_index
        self.attention_type = config.attention_types()[layer_index]
        self.attn_norm = RMSNorm(config.hidden_size)
        if self.attention_type == "kda":
            self.mixer = KimiDeltaAttention(config.kda)
        elif self.attention_type == "mla":
            self.mixer = GatedMLA(config.mla)
        else:
            raise ValueError("unknown attention type %r" % (self.attention_type,))
        self.ffn_norm = RMSNorm(config.hidden_size)
        self.ffn = FAGBTD(config.ffn)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x + self.mixer(self.attn_norm(x))
        x = x + self.ffn(self.ffn_norm(x))
        return x

    def step(
        self,
        x: torch.Tensor,
        cache: dict[str, Any] | None,
    ) -> tuple[torch.Tensor, dict[str, Any]]:
        mixer_cache = None if cache is None else cache.get("mixer")
        mixer_out, next_mixer_cache = self.mixer.step(
            self.attn_norm(x), mixer_cache
        )
        x = x + mixer_out
        x = x + self.ffn(self.ffn_norm(x))
        return x, {"mixer": next_mixer_cache}


class MPGGenerator(nn.Module):
    def __init__(self, config: GeneratorConfig) -> None:
        super().__init__()
        self.config = config
        self.token_embedding = nn.Embedding(
            config.vocab_size, config.hidden_size
        )
        self.layers = nn.ModuleList(
            MPGDecoderLayer(config, index)
            for index in range(config.num_layers)
        )
        self.final_norm = RMSNorm(config.hidden_size)
        self.lm_head = nn.Linear(
            config.hidden_size, config.vocab_size, bias=False
        )
        if config.tie_word_embeddings:
            self.lm_head.weight = self.token_embedding.weight
        self.apply(self._init_weights)

    @staticmethod
    def _init_weights(module: nn.Module) -> None:
        if isinstance(module, nn.Linear):
            nn.init.normal_(module.weight, mean=0.0, std=0.02)
            if module.bias is not None:
                nn.init.zeros_(module.bias)
        elif isinstance(module, nn.Embedding):
            nn.init.normal_(module.weight, mean=0.0, std=0.02)
        elif isinstance(module, nn.Conv1d):
            nn.init.normal_(module.weight, mean=0.0, std=0.02)

    def _embed(
        self,
        input_ids: torch.Tensor | None,
        inputs_embeds: torch.Tensor | None,
    ) -> torch.Tensor:
        if input_ids is not None and inputs_embeds is not None:
            raise ValueError("pass exactly one of input_ids or inputs_embeds")
        if input_ids is None and inputs_embeds is None:
            raise ValueError("pass one of input_ids or inputs_embeds")
        if inputs_embeds is not None:
            if inputs_embeds.dim() != 3:
                raise ValueError(
                    "inputs_embeds must be [batch, seq, hidden], got %s"
                    % (tuple(inputs_embeds.shape),)
                )
            return inputs_embeds
        assert input_ids is not None
        if input_ids.dim() != 2:
            raise ValueError(
                "input_ids must be [batch, seq], got %s"
                % (tuple(input_ids.shape),)
            )
        return self.token_embedding(input_ids)

    def forward(
        self,
        input_ids: torch.Tensor | None = None,
        inputs_embeds: torch.Tensor | None = None,
        labels: torch.Tensor | None = None,
    ) -> CausalLMOutput:
        hidden = self._embed(input_ids, inputs_embeds)
        for layer in self.layers:
            hidden = layer(hidden)
        hidden = self.final_norm(hidden)
        logits = self.lm_head(hidden)
        loss = None
        if labels is not None:
            if labels.shape[:2] != logits.shape[:2]:
                raise ValueError(
                    "labels shape %s != logits shape %s"
                    % (tuple(labels.shape), tuple(logits.shape))
                )
            loss = F.cross_entropy(
                logits.reshape(-1, logits.size(-1)),
                labels.reshape(-1),
                ignore_index=-100,
            )
        return CausalLMOutput(logits=logits, loss=loss)

    def forward_step(
        self,
        input_ids: torch.Tensor | None = None,
        inputs_embeds: torch.Tensor | None = None,
        cache: list[dict[str, Any] | None] | None = None,
    ) -> tuple[torch.Tensor, list[dict[str, Any]]]:
        """Decode one token (or one multimodal input step) with a layer cache."""
        hidden = self._embed(input_ids, inputs_embeds)
        if hidden.size(1) != 1:
            raise ValueError("forward_step expects exactly one sequence step")
        if cache is None:
            cache = [None for _ in range(len(self.layers))]
        if len(cache) != len(self.layers):
            raise ValueError("cache length must equal num_layers")
        next_cache: list[dict[str, Any]] = []
        for block, layer_cache in zip(self.layers, cache):
            hidden, updated = block.step(hidden, layer_cache)
            next_cache.append(updated)
        hidden = self.final_norm(hidden)
        return self.lm_head(hidden), next_cache

    @torch.inference_mode()
    def generate(
        self,
        input_ids: torch.Tensor | None = None,
        inputs_embeds: torch.Tensor | None = None,
        max_new_tokens: int = 32,
        temperature: float = 1.0,
        top_k: int = 0,
        eos_token_id: int | None = None,
    ) -> torch.Tensor:
        """Autoregressive decode.

        If ``input_ids`` is given, returns prompt + generated token ids.  If
        ``inputs_embeds`` is given (for example, a modality-token prefix), the
        returned tensor contains generated token ids only.
        """
        self.eval()
        if input_ids is None and inputs_embeds is None:
            raise ValueError("pass input_ids or inputs_embeds")
        if input_ids is not None and inputs_embeds is not None:
            raise ValueError("pass exactly one of input_ids or inputs_embeds")
        cache = None
        if input_ids is not None:
            if input_ids.dim() != 2 or input_ids.size(1) == 0:
                raise ValueError("input_ids must be non-empty [batch, seq]")
            for position in range(input_ids.size(1)):
                logits, cache = self.forward_step(
                    input_ids=input_ids[:, position : position + 1],
                    cache=cache,
                )
            generated = input_ids
            batch = input_ids.size(0)
            device = input_ids.device
        else:
            assert inputs_embeds is not None
            if inputs_embeds.dim() != 3 or inputs_embeds.size(1) == 0:
                raise ValueError(
                    "inputs_embeds must be non-empty [batch, seq, hidden]"
                )
            for position in range(inputs_embeds.size(1)):
                logits, cache = self.forward_step(
                    inputs_embeds=inputs_embeds[:, position : position + 1],
                    cache=cache,
                )
            batch = inputs_embeds.size(0)
            device = inputs_embeds.device
            generated = torch.empty(
                (batch, 0), dtype=torch.long, device=device
            )

        for _ in range(max_new_tokens):
            assert logits is not None
            next_logits = logits[:, -1] / max(temperature, 1e-5)
            if top_k > 0:
                values, _ = torch.topk(
                    next_logits, min(top_k, next_logits.size(-1))
                )
                next_logits[next_logits < values[:, [-1]]] = -float("inf")
            next_token = torch.multinomial(
                next_logits.softmax(dim=-1), num_samples=1
            )
            generated = torch.cat((generated, next_token), dim=1)
            if eos_token_id is not None and torch.all(
                next_token == eos_token_id
            ):
                break
            logits, cache = self.forward_step(
                inputs_embeds=self.token_embedding(next_token),
                cache=cache,
            )
        return generated

    def num_parameters(self, trainable_only: bool = True) -> int:
        parameters = self.parameters()
        if trainable_only:
            parameters = (
                parameter for parameter in parameters if parameter.requires_grad
            )
        return sum(parameter.numel() for parameter in parameters)
