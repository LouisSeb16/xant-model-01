import torch
import torch.nn as nn
import torch.nn.functional as F

block, dim, heads, layers = 64, 64, 4, 3

class Head(nn.Module):
    def __init__(self):
        super().__init__()
        size = dim // heads
        self.q = nn.Linear(dim, size, bias=False)
        self.k = nn.Linear(dim, size, bias=False)
        self.v = nn.Linear(dim, size, bias=False)

    def forward(self, x):
        T = x.shape[1]
        q, k, v = self.q(x), self.k(x), self.v(x)
        scores = q @ k.transpose(-2, -1) / k.shape[-1]**0.5
        scores = scores.masked_fill(torch.tril(torch.ones(T, T)) == 0, float("-inf"))
        return F.softmax(scores, dim=-1) @ v

class Block(nn.Module):
    def __init__(self):
        super().__init__()
        self.heads = nn.ModuleList([Head() for _ in range(heads)])
        self.proj = nn.Linear(dim, dim)
        self.norm1 = nn.LayerNorm(dim)
        self.norm2 = nn.LayerNorm(dim)
        self.think = nn.Sequential(nn.Linear(dim, 4*dim), nn.GELU(), nn.Linear(4*dim, dim))

    def forward(self, x):
        n = self.norm1(x)
        x = x + self.proj(torch.cat([h(n) for h in self.heads], dim=-1))
        x = x + self.think(self.norm2(x))
        return x

class GPT(nn.Module):
    def __init__(self, V):
        super().__init__()
        self.token_emb = nn.Embedding(V, dim)
        self.pos_emb = nn.Embedding(block, dim)
        self.blocks = nn.Sequential(*[Block() for _ in range(layers)])
        self.norm = nn.LayerNorm(dim)
        self.out = nn.Linear(dim, V)

    def forward(self, x):
        x = self.token_emb(x) + self.pos_emb(torch.arange(x.shape[1]))
        return self.out(self.norm(self.blocks(x)))