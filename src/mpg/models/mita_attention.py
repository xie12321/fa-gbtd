# Adapted from MoonshotAI/MoBA/moba/moba_efficient.py
# https://github.com/MoonshotAI/MoBA/blob/master/moba/moba_efficient.py
# Modifications by Qishuai Wen, 2026-1-5

import torch
import torch.nn as nn
from torch.nn import functional as F

from einops import rearrange, repeat
from typing import Any, Callable, Dict, Optional, Set, Tuple, Type, Union, List

try:
    from .mixed_attention import MixedAttention
except Exception:  # CPU-only environments may not have flash-attn installed.
    MixedAttention = None


class MiTA_Attention(nn.Module):
    def __init__(
            self,
            dim: int,
            num_heads: int = 8,
            qkv_bias: bool = False,
            qk_norm: bool = False,
            proj_bias: bool = True,
            attn_drop: float = 0.,
            proj_drop: float = 0.,
            norm_layer: Type[nn.Module] = nn.LayerNorm,
            pool_size=5,
            kv_topk=5,
            use_flash=True,
    ) -> None:
        super().__init__()
        assert dim % num_heads == 0, 'dim should be divisible by num_heads'
        self.num_heads = num_heads
        self.head_dim = dim // num_heads
        self.scale = self.head_dim ** -0.5
        self.fused_attn = None  # dummy

        self.qkv = nn.Linear(dim, dim * 3, bias=qkv_bias)
        self.q_norm = norm_layer(self.head_dim) if qk_norm else nn.Identity()
        self.k_norm = norm_layer(self.head_dim) if qk_norm else nn.Identity()
        self.attn_drop = nn.Dropout(attn_drop)
        self.proj = nn.Linear(dim, dim, bias=proj_bias)
        self.proj_drop = nn.Dropout(proj_drop)
        
        # averge pooling
        self.pool_size = pool_size
        self.num_expert = self.pool_size ** 2
        self.kv_topk = kv_topk ** 2
        self.pool = nn.AdaptiveAvgPool2d(output_size=(self.pool_size, self.pool_size))
        self.use_flash = use_flash
        # The reference path uses the router and top-k selection without
        # materializing a dense N x N matrix.
        
    def _mita_reference(self, query, key, value, router, router_topk=1, kv_topk=16):
        """Pure-PyTorch MiTA attention for CPU/tests and non-flash devices.

        This is the same mixed-softmax computation as the FlashAttention path:
        each query attends to all router/agent keys plus the top-k original
        keys selected by its assigned router.
        """
        assert router_topk == 1, "This version only supports router_topk=1"
        B, H, N, d = query.shape
        M = router.shape[2]
        scale = d ** -0.5
        K = min(int(kv_topk), N)

        router_attn_key = torch.matmul(router, key.transpose(-2, -1))
        router_topk_key_idx = router_attn_key.topk(
            K, dim=-1, largest=True, sorted=False
        ).indices  # [B, H, M, K]

        agent_value = F.scaled_dot_product_attention(router, key, value)
        gate = torch.matmul(router, query.transpose(-2, -1))
        expert_idx = torch.argmax(gate, dim=-2)  # [B, H, N]

        router_logits = torch.matmul(query, router.transpose(-2, -1)) * scale
        outputs = []
        for b in range(B):
            for h in range(H):
                # Each query uses the top-k set of its assigned router.
                selected = router_topk_key_idx[b, h][expert_idx[b, h]]
                k_sel = key[b, h][selected]
                v_sel = value[b, h][selected]
                logits_keys = (
                    torch.einsum("nd,nkd->nk", query[b, h], k_sel) * scale
                )
                probs = torch.softmax(
                    torch.cat((router_logits[b, h], logits_keys), dim=-1),
                    dim=-1,
                )
                out_bh = (
                    torch.matmul(probs[:, :M], agent_value[b, h])
                    + torch.einsum("nk,nkd->nd", probs[:, M:], v_sel)
                )
                outputs.append(out_bh)
        return torch.stack(outputs, dim=0).view(B, H, N, d).to(query.dtype)

    def mita(self, query, key, value, router, router_topk=1, kv_topk=16):
        """
        query, key, value: [B, H, N, d]
        router: [B, H, M, d]
        """
        if not (
            query.is_cuda
            and MixedAttention is not None
            and self.use_flash
            and query.dtype in (torch.float16, torch.bfloat16)
        ):
            return self._mita_reference(
                query, key, value, router,
                router_topk=router_topk, kv_topk=kv_topk,
            )
        B, H, N, d = query.shape
        M = router.shape[2]
        scale = d ** -0.5
        
        MHarangeBdim3_plus_arangeHdim3 = (M * H) * torch.arange(0, B, device=query.device).view(B, 1, 1) + torch.arange(0, H, device=query.device).view(1, H, 1)
        NHarangeBdim4_plus_arangeHdim4 = (N * H) * torch.arange(0, B, device=query.device).view(B, 1, 1, 1) + torch.arange(0, H, device=query.device).view(1, H, 1, 1)
        agent_attn_cu_seqlen_q = N * torch.arange(0, B+1, dtype=torch.int32, device=query.device)
        agent_attn_cu_seqlen_kv = M * torch.arange(0, B+1, dtype=torch.int32, device=query.device)
            
        # assign keys to routers
        router_attn_key = router @ key.transpose(-2, -1)  # [B, H, M, N]
        _, router_topk_key_idx = router_attn_key.topk(kv_topk, dim=-1, largest=True, sorted=False)  # [B, H, M, kv_topk]

        # compress values via routers (i.e., agents)
        agent_value = F.scaled_dot_product_attention(router, key, value)

        # assign queries to experts
        gate = router @ query.transpose(-2, -1)  # [B, H, M, N]
        assert router_topk == 1, f"This version only supports router_topk=1, but receives router_topk={router_topk}."
        expert_idx = torch.argmax(gate, dim=-2)  # [B, H, N]

        # align with MoBA ...
        # index the expert in 0~M-1 -> index the expert in 0~B*M*H-1
        expert_idx = MHarangeBdim3_plus_arangeHdim3 + H * expert_idx 
        expert_idx = expert_idx.permute(0, 2, 1).flatten()  # [B, H, N] -> [B, N, H] -> [B*N*H]
        query = query.permute(0, 2, 1, 3).reshape(-1, H, d)  # [B, H, N, d] -> [B, N, H, d]
        moba_q_sh_indices = torch.argsort(expert_idx, stable=False)  # index the query in 0~B*N*H-1
        moba_q = query.reshape(-1, d)[moba_q_sh_indices].unsqueeze(-2)  # [B, N, H, d] -> [B*N*H, d] -> [B*N*H, 1, d]
        moba_seqlen_q = torch.bincount(expert_idx, minlength=B*M*H)

        # cut off zero experts
        q_zero_mask = moba_seqlen_q == 0
        valid_expert_mask = ~q_zero_mask
        zero_expert_count = q_zero_mask.sum()    
        if zero_expert_count > 0:
            moba_seqlen_q = moba_seqlen_q[valid_expert_mask]
        moba_cu_seqlen_q = torch.cat((torch.tensor([0], device=query.device, dtype=moba_seqlen_q.dtype), moba_seqlen_q.cumsum(dim=0)), dim=0).to(torch.int32)

        # index top-{kv_topk} key-value paris in 0~N -> ... 0~B*N*H-1
        router_topk_key_idx = NHarangeBdim4_plus_arangeHdim4 + router_topk_key_idx * H
        router_topk_key_idx = router_topk_key_idx.permute(0, 2, 1, 3).reshape(-1, kv_topk)  # [B, H, M, kv_topk] -> [B, M, H, kv_topk] -> [B*M*H, kv_topk] 
        if zero_expert_count > 0:
            assert valid_expert_mask.sum() == router_topk_key_idx.shape[0] - zero_expert_count
            router_topk_key_idx = router_topk_key_idx[valid_expert_mask]  #  [vB*M*H, kv_topk] 
        key = key.permute(0, 2, 1, 3).reshape(-1, d)   # [B, H, N, d] -> [B, N, H, d] -> [B*N*H, d] 
        value = value.permute(0, 2, 1, 3).reshape(-1, d)
        router_topk_key = key[router_topk_key_idx]  # [vB*M*H, kv_topk, d]
        router_topk_value = value[router_topk_key_idx]

        moba_kv = torch.cat((router_topk_key.flatten(start_dim=0, end_dim=1).unsqueeze(1), router_topk_value.flatten(start_dim=0, end_dim=1).unsqueeze(1)), dim=1).unsqueeze(2)  # [vB*M*H, 2, 1, kv_topk, d]
        moba_cu_seqlen_kv = (torch.arange(0, B*M*H + 1 - zero_expert_count, dtype=torch.int32, device=query.device) * kv_topk)

        # shape check
        assert moba_cu_seqlen_kv.shape == moba_cu_seqlen_q.shape, f"moba_cu_seqlen_kv.shape != moba_cu_seqlen_q.shape {moba_cu_seqlen_kv.shape} != {moba_cu_seqlen_q.shape}"

        query = query.reshape(-1, H, d)    # [B, N, H, d] -> [B*N, H, d]
        router = router.permute(0, 2, 1, 3).reshape(-1, H, d)    # [B, H, M, d] -> [B, M, H, d] -> [B*M, H, d]
        agent_value = agent_value.permute(0, 2, 1, 3).reshape(-1, H, d)    # [B, H, M, d] -> [B, M, H, d] -> [B*M, H, d]
            
        output = MixedAttention.apply(
            query,  # param q
            router * scale,  # param k, smooth the attention weights on router/agent_key
            agent_value,  # param v
            agent_attn_cu_seqlen_q,  # param self_attn_cu_seqlens_q
            agent_attn_cu_seqlen_kv,  # param self_attn_cu_seqlens_kv
            moba_q,  # param moba_q
            moba_kv,  # param moba_kv
            moba_cu_seqlen_q,  # param moba_cu_seqlen_q
            moba_cu_seqlen_kv,  # param moba_cu_seqlen_kv
            moba_seqlen_q.max().item(),  # max_seqlen
            M,  # param max_seqlen_agent
            kv_topk,  # param moba_chunk_size
            moba_q_sh_indices,  # param moba_q_sh_indices
        )
        output = rearrange(output, "(B N) H d -> B H N d", B=B)
        return output

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # print('using mita attention')
        B, N, C = x.shape
        qkv = self.qkv(x).reshape(B, N, 3, C).permute(2, 0, 1, 3)  # [3, B ,N, C]
        q, k, v = qkv.unbind(0)  # [B, N, C]
        
        H = W = int(N ** 0.5)
        router = self.pool(q[:, :-1, :].reshape(B, H, W, C).permute(0, 3, 1, 2)).reshape(B, C, -1).permute(0, 2, 1)  # notice: include the cls token, ditch the last token

        q = q.reshape(B, N, self.num_heads, self.head_dim).permute(0, 2, 1, 3)
        k = k.reshape(B, N, self.num_heads, self.head_dim).permute(0, 2, 1, 3)
        v = v.reshape(B, N, self.num_heads, self.head_dim).permute(0, 2, 1, 3)
        router = router.reshape(B, self.num_expert, self.num_heads, self.head_dim).permute(0, 2, 1, 3)
        
        x = self.mita(q, k, v, router, router_topk=1, kv_topk=self.kv_topk)
        x = x.transpose(1, 2).reshape(B, N, C)
   
        x = self.proj(x)
        x = self.proj_drop(x)
        return x