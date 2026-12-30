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

if os.path.exists("model.pt"):                    # already trained?
    model.load_state_dict(torch.load("model.pt"))
    print("loaded saved weights")
else:
    best = float("inf")                           # infinity, so the first score beats it
    for step in range(3001):
        loss = loss_on(train)
        opt.zero_grad()
        loss.backward()
        opt.step()
        if step % 100 == 0:
            with torch.no_grad():
                test_loss = loss_on(test).item()
            print(step, "train", round(loss.item(), 2), "test", round(test_loss, 2))
            if test_loss < best:                  # save only when test improves
                best = test_loss
                torch.save(model.state_dict(), "model.pt")
    model.load_state_dict(torch.load("model.pt")) # go back to the best version

while True:                                   # loop until you type quit
    prompt = input("\nstart (or quit): ").lower()
    if prompt == "quit":
        break
    ids = [to_id[c] for c in prompt if c in to_id]   # skip characters it never saw
    if not ids:
        print("type some letters")
        continue
    temp = float(input("temperature (e.g. 0.8): ") or 0.8)   # Enter = 0.8
    temp = max(temp, 0.01)                    # avoid dividing by zero
    context = torch.tensor([ids])
    with torch.no_grad():                     # not training, just using it
        for _ in range(300):
            scores = model(context[:, -block:])[0, -1]
            probs = F.softmax(scores / temp, dim=0)          # temperature acts here
            nxt = torch.multinomial(probs, 1).view(1, 1)
            context = torch.cat([context, nxt], dim=1)
    print("".join(chars[i] for i in context[0].tolist()))