"""LLaMA-style causal backbone shared by all four StepJEPA roles.

The paper (Sec. 2.1) insists on a *single* backbone f_theta reused as encoder,
predictor, decoder and readout, distinguished only by role embeddings, masks and
position ids.  This module is that backbone; it knows nothing about steps.
"""

from __future__ import annotations

import math
from typing import Optional

import torch
import torch.nn as nn
import torch.nn.functional as F

from .config import BackboneCfg


class RMSNorm(nn.Module):
    def __init__(self, d: int, eps: float = 1e-5):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(d))
        self.eps = eps

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        dt = x.dtype
        x = x.float()
        x = x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + self.eps)
        return (x * self.weight.float()).to(dt)


def layer_norm_free(x: torch.Tensor, eps: float = 1e-5) -> torch.Tensor:
    """Parameter-free LayerNorm used on every latent state (Sec. 2.2 E/P)."""
    dt = x.dtype
    x = x.float()
    x = (x - x.mean(-1, keepdim=True)) * torch.rsqrt(x.var(-1, unbiased=False, keepdim=True) + eps)
    return x.to(dt)


def build_rope_cache(d_head: int, max_pos: int, theta: float, device, dtype=torch.float32):
    inv = 1.0 / (theta ** (torch.arange(0, d_head, 2, device=device).float() / d_head))
    t = torch.arange(max_pos, device=device).float()
    freqs = torch.outer(t, inv)
    return freqs.cos().to(dtype), freqs.sin().to(dtype)


def apply_rope(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor, pos: torch.Tensor) -> torch.Tensor:
    # x: [B, H, L, Dh]; pos: [B, L]
    c = cos[pos][:, None, :, :]  # [B,1,L,Dh/2]
    s = sin[pos][:, None, :, :]
    x1, x2 = x[..., 0::2], x[..., 1::2]
    out = torch.empty_like(x)
    out[..., 0::2] = x1 * c - x2 * s
    out[..., 1::2] = x1 * s + x2 * c
    return out


class Attention(nn.Module):
    def __init__(self, cfg: BackboneCfg):
        super().__init__()
        self.n_heads = cfg.n_heads
        self.d_head = cfg.d_model // cfg.n_heads
        self.q_proj = nn.Linear(cfg.d_model, cfg.d_model, bias=False)
        self.k_proj = nn.Linear(cfg.d_model, cfg.d_model, bias=False)
        self.v_proj = nn.Linear(cfg.d_model, cfg.d_model, bias=False)
        self.o_proj = nn.Linear(cfg.d_model, cfg.d_model, bias=False)
        self.dropout = cfg.dropout

    def forward(self, x, mask, rope, pos, use_dropout: bool):
        B, L, _ = x.shape
        q = self.q_proj(x).view(B, L, self.n_heads, self.d_head).transpose(1, 2)
        k = self.k_proj(x).view(B, L, self.n_heads, self.d_head).transpose(1, 2)
        v = self.v_proj(x).view(B, L, self.n_heads, self.d_head).transpose(1, 2)
        if rope is not None:
            cos, sin = rope
            q = apply_rope(q, cos, sin, pos)
            k = apply_rope(k, cos, sin, pos)
        o = F.scaled_dot_product_attention(
            q, k, v, attn_mask=mask, dropout_p=self.dropout if use_dropout else 0.0
        )
        o = o.transpose(1, 2).contiguous().view(B, L, -1)
        return self.o_proj(o)


class Block(nn.Module):
    def __init__(self, cfg: BackboneCfg):
        super().__init__()
        self.ln1 = RMSNorm(cfg.d_model, cfg.rms_eps)
        self.attn = Attention(cfg)
        self.ln2 = RMSNorm(cfg.d_model, cfg.rms_eps)
        self.w1 = nn.Linear(cfg.d_model, cfg.d_ff, bias=False)
        self.w3 = nn.Linear(cfg.d_model, cfg.d_ff, bias=False)
        self.w2 = nn.Linear(cfg.d_ff, cfg.d_model, bias=False)
        self.drop = nn.Dropout(cfg.dropout)

    def forward(self, x, mask, rope, pos, use_dropout: bool):
        x = x + self.drop(self.attn(self.ln1(x), mask, rope, pos, use_dropout))
        h = self.ln2(x)
        x = x + self.drop(self.w2(F.silu(self.w1(h)) * self.w3(h)))
        return x


class Backbone(nn.Module):
    def __init__(self, cfg: BackboneCfg):
        super().__init__()
        self.cfg = cfg
        self.embed = nn.Embedding(cfg.vocab_size, cfg.d_model)
        self.pos_emb = nn.Embedding(cfg.max_pos, cfg.d_model) if cfg.pos == "abs" else None
        self.layers = nn.ModuleList([Block(cfg) for _ in range(cfg.n_layers)])
        self.norm = RMSNorm(cfg.d_model, cfg.rms_eps)
        self.lm_head = nn.Linear(cfg.d_model, cfg.vocab_size, bias=False)
        if cfg.tie_embeddings:
            self.lm_head.weight = self.embed.weight
        self._rope = None
        self.apply(self._init)

    def _init(self, m):
        if isinstance(m, nn.Linear):
            nn.init.normal_(m.weight, mean=0.0, std=0.02)
        elif isinstance(m, nn.Embedding):
            nn.init.normal_(m.weight, mean=0.0, std=0.02)

    def rope_cache(self, device):
        if self._rope is None or self._rope[0].device != device:
            self._rope = build_rope_cache(
                self.cfg.d_model // self.cfg.n_heads, self.cfg.max_pos, self.cfg.rope_theta, device
            )
        return self._rope

    def embed_tokens(self, ids: torch.Tensor, pos: torch.Tensor) -> torch.Tensor:
        e = self.embed(ids)
        if self.pos_emb is not None:
            e = e + self.pos_emb(pos)
        return e

    def forward_embeds(
        self,
        inputs_embeds: torch.Tensor,
        pos: torch.Tensor,
        mask: torch.Tensor,
        use_dropout: bool = True,
    ) -> torch.Tensor:
        """mask: [B,1,L,L] bool, True = may attend."""
        rope = self.rope_cache(inputs_embeds.device) if self.cfg.pos == "rope" else None
        x = inputs_embeds
        amp = self.cfg.amp and inputs_embeds.is_cuda
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=amp):
            for layer in self.layers:
                x = layer(x, mask, rope, pos, use_dropout)
            return self.norm(x)

    def forward(self, ids, pos, mask, use_dropout: bool = True):
        return self.forward_embeds(self.embed_tokens(ids, pos), pos, mask, use_dropout)

    def logits(self, h: torch.Tensor) -> torch.Tensor:
        amp = self.cfg.amp and h.is_cuda
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=amp):
            return self.lm_head(h)

    def n_non_embedding(self) -> int:
        total = sum(p.numel() for p in self.parameters())
        emb = self.embed.weight.numel()
        if not self.cfg.tie_embeddings:
            emb += self.lm_head.weight.numel()
        if self.pos_emb is not None:
            emb += self.pos_emb.weight.numel()
        return total - emb


def causal_mask(L: int, device) -> torch.Tensor:
    return torch.tril(torch.ones(L, L, dtype=torch.bool, device=device))[None, None]


def prefix_block_mask(
    prompt_len: torch.Tensor,
    block_id: torch.Tensor,
    block_len: torch.Tensor,
    L: int,
    device,
) -> torch.Tensor:
    """Shared causal prompt prefix + block-diagonal body.

    block_id[b, i] = -1 for prompt tokens, else the index of the body block that
    token i belongs to.  Body tokens see the whole prompt prefix and every token
    of their own block at index <= their own (causal inside the block).
    """
    B = block_id.shape[0]
    idx = torch.arange(L, device=device)
    is_prompt = block_id < 0
    # prompt rows: causal over prompt only
    causal = idx[None, :] <= idx[:, None]
    m_prompt = causal[None] & is_prompt[:, None, :] & is_prompt[:, :, None]
    # body rows: full prompt prefix (up to that example's prompt length) + own block causal
    sees_prompt = (idx[None, :] < prompt_len[:, None]) & is_prompt
    own_block = (block_id[:, :, None] == block_id[:, None, :]) & (block_id[:, :, None] >= 0)
    within = own_block & causal[None]
    m_body = (sees_prompt[:, None, :] | within) & (~is_prompt)[:, :, None]
    m = m_prompt | m_body
    return m[:, None]
