import torch
import torch.nn as nn
import torch.nn.functional as F
import os

text = open("data.txt", encoding="utf-8").read().lower()
chars = sorted(set(text))
to_id = {ch: i for i, ch in enumerate(chars)}
V = len(chars)
data = torch.tensor([to_id[c] for c in text])
cut = int(len(data) * 0.9)
train, test = data[:cut], data[cut:]      # first 90% to learn, last 10% to check
block, dim, heads, layers = 64, 64, 4, 3

class Head(nn.Module):                    # one attention search, as in project 4
    def __init__(self):
        super().__init__()
        size = dim // heads               # // = divide, whole number
        self.q = nn.Linear(dim, size, bias=False)
        self.k = nn.Linear(dim, size, bias=False)
        self.v = nn.Linear(dim, size, bias=False)

    def forward(self, x):
        T = x.shape[1]
        q, k, v = self.q(x), self.k(x), self.v(x)
        scores = q @ k.transpose(-2, -1) / k.shape[-1]**0.5
        scores = scores.masked_fill(torch.tril(torch.ones(T, T)) == 0, float("-inf"))
        return F.softmax(scores, dim=-1) @ v

class Block(nn.Module):                   # one Transformer layer
    def __init__(self):
        super().__init__()
        self.heads = nn.ModuleList([Head() for _ in range(heads)])
        self.proj = nn.Linear(dim, dim)
        self.norm1 = nn.LayerNorm(dim)    # keeps numbers in a steady range
        self.norm2 = nn.LayerNorm(dim)
        self.think = nn.Sequential(nn.Linear(dim, 4*dim), nn.GELU(), nn.Linear(4*dim, dim))

    def forward(self, x):
        n = self.norm1(x)
        x = x + self.proj(torch.cat([h(n) for h in self.heads], dim=-1))  # gather
        x = x + self.think(self.norm2(x))                                 # process
        return x

class GPT(nn.Module):
    def __init__(self):
        super().__init__()
        self.token_emb = nn.Embedding(V, dim)
        self.pos_emb = nn.Embedding(block, dim)
        self.blocks = nn.Sequential(*[Block() for _ in range(layers)])  # * unpacks, like ...
        self.norm = nn.LayerNorm(dim)
        self.out = nn.Linear(dim, V)

    def forward(self, x):
        x = self.token_emb(x) + self.pos_emb(torch.arange(x.shape[1]))
        return self.out(self.norm(self.blocks(x)))

def loss_on(d):                           # def = function
    starts = torch.randint(0, len(d) - block - 1, (32,))
    x = torch.stack([d[s:s+block] for s in starts])
    y = torch.stack([d[s+1:s+block+1] for s in starts])
    return F.cross_entropy(model(x).reshape(-1, V), y.reshape(-1))

model = GPT()
opt = torch.optim.AdamW(model.parameters(), lr=0.003)

# the new text (the vocabulary still comes from data.txt)
new_text = open("finetune.txt", encoding="utf-8").read().lower()
new_data = torch.tensor([to_id[c] for c in new_text if c in to_id])
print("characters used:", len(new_data), "skipped:", len(new_text) - len(new_data))
cut2 = int(len(new_data) * 0.9)
new_train, new_test = new_data[:cut2], new_data[cut2:]
if len(new_test) <= block + 1:
    raise SystemExit("finetune.txt is too short, add more text")

def score(d):                                 # average of 10 batches, less wobble
    with torch.no_grad():
        return sum(loss_on(d).item() for _ in range(10)) / 10

def sample():
    context = torch.tensor([[to_id[c] for c in "the "]])
    with torch.no_grad():
        for _ in range(300):
            scores = model(context[:, -block:])[0, -1]
            nxt = torch.multinomial(F.softmax(scores / 0.8, dim=0), 1).view(1, 1)
            context = torch.cat([context, nxt], dim=1)
    return "".join(chars[i] for i in context[0].tolist())

model.load_state_dict(torch.load("model.pt"))   # start from Shakespeare
print("\n--- BEFORE ---\n" + sample())

opt = torch.optim.AdamW(model.parameters(), lr=0.0005)   # smaller steps: adjust, don't overwrite
best = float("inf")
for step in range(501):
    if step % 50 == 0:
        test_loss = score(new_test)
        print(step, "train", round(score(new_train), 2), "test", round(test_loss, 2))
        if test_loss < best:
            best = test_loss
            torch.save(model.state_dict(), "model-finetuned.pt")  # model.pt stays safe
    loss = loss_on(new_train)
    opt.zero_grad()
    loss.backward()
    opt.step()

model.load_state_dict(torch.load("model-finetuned.pt"))
print("\n--- AFTER ---\n" + sample())