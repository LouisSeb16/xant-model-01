import torch
import torch.nn as nn
import torch.nn.functional as F

text = open("data.txt", encoding="utf-8").read().lower()
chars = sorted(set(text))
to_id = {ch: i for i, ch in enumerate(chars)}
V = len(chars)
data = torch.tensor([to_id[c] for c in text])
block = 16      # context: how many characters it can look back
dim = 32        # how many numbers describe each character

class TinyModel(nn.Module):                      # a class, like in JS/TS
    def __init__(self):                          # the constructor; self = this
        super().__init__()
        self.token_emb = nn.Embedding(V, dim)    # which character it is
        self.pos_emb = nn.Embedding(block, dim)  # where it sits
        self.q = nn.Linear(dim, dim, bias=False) # query: what am I looking for?
        self.k = nn.Linear(dim, dim, bias=False) # key: what do I contain?
        self.v = nn.Linear(dim, dim, bias=False) # value: what do I pass on?
        self.out = nn.Linear(dim, V)             # guess the next character

    def forward(self, x):
        T = x.shape[1]                           # length of the input
        h = self.token_emb(x) + self.pos_emb(torch.arange(T))
        scores = self.q(h) @ self.k(h).transpose(-2, -1) / dim**0.5   # @ = matrix multiply
        future = torch.tril(torch.ones(T, T)) == 0
        scores = scores.masked_fill(future, float("-inf"))   # no peeking ahead
        weights = F.softmax(scores, dim=-1)      # how much attention to pay
        h = h + weights @ self.v(h)              # mix in what was attended to
        return self.out(h)

model = TinyModel()
opt = torch.optim.AdamW(model.parameters(), lr=0.01)   # does the weight nudging

for step in range(1001):
    starts = torch.randint(0, len(data) - block - 1, (32,))  # 32 random snippets
    x = torch.stack([data[s:s+block] for s in starts])
    y = torch.stack([data[s+1:s+block+1] for s in starts])   # same, shifted by one
    loss = F.cross_entropy(model(x).reshape(-1, V), y.reshape(-1))
    opt.zero_grad()
    loss.backward()
    opt.step()
    if step % 200 == 0:
        print(step, loss.item())

context = torch.tensor([[to_id[text[0]]]])
for _ in range(300):
    scores = model(context[:, -block:])[0, -1]   # guesses after the last character
    nxt = torch.multinomial(F.softmax(scores, dim=0), 1).view(1, 1)
    context = torch.cat([context, nxt], dim=1)
print("".join(chars[i] for i in context[0].tolist()))