"""The transformer of Parts IV and V: GPT-2's architecture at any size.

Chapters 17 to 21 build it piece by piece, and Chapter 23 loads GPT-2's weights into it.
"""
import math

import torch
import torch.nn.functional as F
from torch import nn


# @listing attention
class Attention(nn.Module):
    def __init__(self, width, heads):
        super().__init__()
        self.heads = heads
        self.qkv = nn.Linear(width, 3 * width)
        self.proj = nn.Linear(width, width)

    def forward(self, x):
        N, T, D = x.shape
        H = self.heads
        q, k, v = self.qkv(x).view(N, T, 3, H, D // H).permute(2, 0, 3, 1, 4)
        scores = q @ k.transpose(-2, -1) / math.sqrt(D // H)
        future = torch.triu(torch.ones(T, T, dtype=torch.bool), diagonal=1)
        self.weights = scores.masked_fill(future, float("-inf")).softmax(dim=-1)
        out = (self.weights @ v).transpose(1, 2).reshape(N, T, D)
        return self.proj(out)
# @end


# @listing block
class Block(nn.Module):
    def __init__(self, width, heads):
        super().__init__()
        self.ln1 = nn.LayerNorm(width)
        self.attn = Attention(width, heads)
        self.ln2 = nn.LayerNorm(width)
        self.fc = nn.Linear(width, 4 * width)
        self.proj = nn.Linear(4 * width, width)

    def forward(self, x):
        x = x + self.attn(self.ln1(x))
        return x + self.proj(F.gelu(self.fc(self.ln2(x)), approximate="tanh"))
# @end


# @listing gpt
class GPT(nn.Module):
    def __init__(self, vocab, width, layers, heads, context):
        super().__init__()
        self.tok = nn.Embedding(vocab, width)
        self.pos = nn.Embedding(context, width)
        self.blocks = nn.ModuleList([Block(width, heads) for _ in range(layers)])
        self.ln = nn.LayerNorm(width)

    def forward(self, ids):
        x = self.tok(ids) + self.pos(torch.arange(ids.shape[1]))
        for block in self.blocks:
            x = block(x)
        return self.ln(x) @ self.tok.weight.T
# @end
