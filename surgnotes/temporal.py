"""LoViT-style temporal step model on per-second frame features.

Like LoViT (Liu et al., 2023): short and long local transformers, a global branch over the video so far,
and a phase-transition map with an L1 loss. Differences: features from our fine-tuned ResNet-50, exact
attention over 10 s blocks instead of ProbSparse, and an MLP to fuse the branches.
causal=True only looks at the past (online), causal=False also looks ahead (offline)"""
import math

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn


def sinusoid(n, dim, device):
    """Sine/cosine position code for positions 0..n-1"""
    pos = torch.arange(n, device=device, dtype=torch.float32)[:, None]
    freq = torch.exp(torch.arange(0, dim, 2, device=device, dtype=torch.float32) * (-math.log(10000.0) / dim))
    pe = torch.zeros(n, dim, device=device)
    pe[:, 0::2] = torch.sin(pos * freq)
    pe[:, 1::2] = torch.cos(pos * freq)
    return pe


class LocalAttention(nn.Module):
    """Self-attention where second t only sees t-before ... t+after, done in chunks"""

    def __init__(self, dim, heads, before, after, dropout):
        super().__init__()
        self.heads, self.before, self.after, self.dropout = heads, before, after, dropout
        self.w = max(before, after, 1)
        self.qkv = nn.Linear(dim, 3 * dim)
        self.proj = nn.Linear(dim, dim)

    def forward(self, x):
        T, dim = x.shape
        w, h, dev = self.w, self.heads, x.device
        n = math.ceil(T / w)
        q, k, v = self.qkv(F.pad(x, (0, 0, 0, n * w - T))).chunk(3, -1)
        k, v = F.pad(k, (0, 0, w, w)), F.pad(v, (0, 0, w, w))
        kidx = torch.arange(n, device=dev)[:, None] * w + torch.arange(3 * w, device=dev)
        kpos = kidx - w
        qpos = torch.arange(n, device=dev)[:, None] * w + torch.arange(w, device=dev)
        d = kpos[:, None, :] - qpos[:, :, None]
        ok = (d >= -self.before) & (d <= self.after) & (kpos[:, None, :] >= 0) & (kpos[:, None, :] < T)
        # padding rows have no keys, let them see everything (their outputs get dropped)
        ok = ok | ~ok.any(-1, keepdim=True)

        def split(t):
            return t.reshape(n, -1, h, dim // h).transpose(1, 2)

        o = F.scaled_dot_product_attention(split(q), split(k[kidx]), split(v[kidx]), attn_mask=ok[:, None],
                                           dropout_p=self.dropout if self.training else 0.0)
        return self.proj(o.transpose(1, 2).reshape(n * w, dim)[:T])


class LocalLayer(nn.Module):
    """Pre-norm transformer layer with windowed attention"""

    def __init__(self, dim, heads, before, after, dropout):
        super().__init__()
        self.n1, self.n2 = nn.LayerNorm(dim), nn.LayerNorm(dim)
        self.attn = LocalAttention(dim, heads, before, after, dropout)
        self.ff = nn.Sequential(nn.Linear(dim, 2 * dim), nn.GELU(), nn.Dropout(dropout), nn.Linear(2 * dim, dim))
        self.drop = nn.Dropout(dropout)

    def forward(self, x):
        x = x + self.drop(self.attn(self.n1(x)))
        return x + self.drop(self.ff(self.n2(x)))


class GlobalBranch(nn.Module):
    """Whole-video context: a transformer over 10 s block averages, read back by each second.
    The causal model only reads blocks that already ended"""

    def __init__(self, dim, heads, block, layers, causal, dropout):
        super().__init__()
        self.block, self.causal = block, causal
        layer = nn.TransformerEncoderLayer(dim, heads, 2 * dim, dropout, batch_first=True, norm_first=True)
        self.enc = nn.TransformerEncoder(layer, layers, enable_nested_tensor=False)
        self.start = nn.Parameter(torch.zeros(1, dim))
        self.nq, self.nkv = nn.LayerNorm(dim), nn.LayerNorm(dim)
        self.cross = nn.MultiheadAttention(dim, heads, dropout=dropout, batch_first=True)

    def forward(self, x):
        T, dim = x.shape
        b, dev = self.block, x.device
        n = math.ceil(T / b)
        sums = F.pad(x, (0, 0, 0, n * b - T)).view(n, b, dim).sum(1)
        counts = torch.full((n, 1), float(b), device=dev)
        counts[-1] = T - (n - 1) * b
        blocks = sums / counts + sinusoid(n, dim, dev)
        mask = torch.ones(n, n, dtype=torch.bool, device=dev).triu(1) if self.causal else None
        g = self.enc(blocks[None], mask=mask)[0]
        kv = self.nkv(torch.cat([self.start, g]))
        blocked = None
        if self.causal:
            ends = torch.arange(n, device=dev) * b + b - 1
            blocked = torch.cat([torch.zeros(T, 1, dtype=torch.bool, device=dev),
                                 ends[None, :] > torch.arange(T, device=dev)[:, None]], 1)
        out, _ = self.cross(self.nq(x)[None], kv[None], kv[None], attn_mask=blocked, need_weights=False)
        return out[0]


class LoViTStyle(nn.Module):
    def __init__(self, in_dim=2048, dim=128, heads=4, short=100, long=500, block=10, causal=True,
                 dropout=0.2, in_dropout=0.5, n_steps=7):
        super().__init__()
        self.dim, self.causal = dim, causal
        sb, sa = (short - 1, 0) if causal else (short // 2, short // 2)
        lb, la = (long - 1, 0) if causal else (long // 2, long // 2)
        self.inp = nn.Sequential(nn.Dropout(in_dropout), nn.Linear(in_dim, dim))
        self.short = nn.Sequential(*[LocalLayer(dim, heads, sb, sa, dropout) for _ in range(2)])
        self.long = nn.Sequential(*[LocalLayer(dim, heads, lb, la, dropout) for _ in range(2)])
        self.glob = GlobalBranch(dim, heads, block, 2, causal, dropout)
        self.fuse = nn.Sequential(nn.LayerNorm(3 * dim), nn.Linear(3 * dim, dim), nn.GELU(), nn.Dropout(dropout))
        self.step_head = nn.Linear(dim, n_steps)
        self.map_head = nn.Linear(dim, 1)

    def forward(self, feats):
        """feats: (seconds, in_dim) for one video -> step logits (seconds, n_steps), transition map logits"""
        x = self.inp(feats) + sinusoid(len(feats), self.dim, feats.device)
        s = self.short(x)
        l = self.long(s)
        g = self.glob(l)
        h = self.fuse(torch.cat([s, l, g], -1))
        return self.step_head(h), self.map_head(h).squeeze(-1)


def transition_map(y, left=3, right=12):
    """LoViT's phase-transition map: 1 at every step change, falling off as a Gaussian, faster before it"""
    t = np.arange(len(y))
    m = np.zeros(len(y))
    for c in np.flatnonzero(np.diff(y)) + 1:
        d = t - c
        g = np.where(d < 0, np.exp(-d ** 2 / (2 * left ** 2)) * (d > -3 * left),
                     np.exp(-d ** 2 / (2 * right ** 2)) * (d < 3 * right))
        m = np.maximum(m, g)
    return m.astype(np.float32)


def step_loss(logits, maps, y, target_map, weights):
    """Class-weighted cross-entropy on the steps plus L1 on the transition map, as in LoViT"""
    return F.cross_entropy(logits, y, weight=weights) + F.l1_loss(torch.sigmoid(maps), target_map)
