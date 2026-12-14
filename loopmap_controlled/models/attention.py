import math

import torch
from torch import nn
from torch.nn import functional as F


class Block(nn.Module):
    def __init__(self, d, h, qk_norm=True, layer_scale=0.01, qkv_bias=True):
        super().__init__()
        self.h = h
        self.n1 = nn.LayerNorm(d)
        self.qkv = nn.Linear(d, 3 * d, bias=qkv_bias)
        self.q_norm = nn.LayerNorm(d // h, eps=1e-5) if qk_norm else nn.Identity()
        self.k_norm = nn.LayerNorm(d // h, eps=1e-5) if qk_norm else nn.Identity()
        self.out = nn.Linear(d, d)
        self.n2 = nn.LayerNorm(d)
        self.mlp = nn.Sequential(nn.Linear(d, 4 * d), nn.GELU(), nn.Linear(4 * d, d))
        if not layer_scale > 0:
            raise ValueError("LayerScale initialization must be positive")
        self.gamma1 = nn.Parameter(torch.full((d,), layer_scale))
        self.gamma2 = nn.Parameter(torch.full((d,), layer_scale))

    def forward(self, x):
        b, t, d = x.shape
        q, k, v = (
            self.qkv(self.n1(x))
            .reshape(b, t, 3, self.h, d // self.h)
            .permute(2, 0, 3, 1, 4)
            .unbind(0)
        )
        q = self.q_norm(q).to(v.dtype)
        k = self.k_norm(k).to(v.dtype)
        a = F.scaled_dot_product_attention(q, k, v).transpose(1, 2).reshape(b, t, d)
        a = self.out(a)
        x = x + self.gamma1 * a
        a = self.mlp(self.n2(x))
        return x + self.gamma2 * a


class DescriptorBlock(Block):
    """Add 30 * cosine(descriptor_i, descriptor_j) to global attention logits.

    Retain self-attention and dense learned attention, including for cameras
    (zero descriptor). Concatenation avoids a quadratic attention bias tensor.
    """

    def forward(self, x, desc):
        b, t, d = x.shape
        q, k, v = (
            self.qkv(self.n1(x))
            .reshape(b, t, 3, self.h, d // self.h)
            .permute(2, 0, 3, 1, 4)
            .unbind(0)
        )
        keys = desc[:, None].expand(-1, self.h, -1, -1)
        key = keys.to(v.dtype) * math.sqrt(30 * math.sqrt(d // self.h))
        q = torch.cat((self.q_norm(q).to(v.dtype), key), -1)
        k = torch.cat((self.k_norm(k).to(v.dtype), key), -1)
        a = F.scaled_dot_product_attention(
            q, k, F.pad(v, (0, 32)), scale=(d // self.h) ** -0.5
        )
        a = a[..., : d // self.h].transpose(1, 2).reshape(b, t, d)
        x = x + self.gamma1 * self.out(a)
        return x + self.gamma2 * self.mlp(self.n2(x))
