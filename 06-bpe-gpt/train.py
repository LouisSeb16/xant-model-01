import os
import torch
import torch.nn.functional as F
import tokenizer                           # your tokenizer.py
from model import GPT, block               # your model.py

text = open("data.txt", encoding="utf-8").read().lower()
if os.path.exists("tokenizer.json"):
    tok = tokenizer.load("tokenizer.json")
    ids = tok.encode(text)
else:
    tok, ids = tokenizer.train(text, 250)
    tok.save("tokenizer.json")

V = len(tok.pieces)
per_token = len(text) / len(ids)           # average characters in one token
print("vocabulary:", V, "characters per token:", round(per_token, 2))

data = torch.tensor(ids)
cut = int(len(data) * 0.9)
train_data, test_data = data[:cut], data[cut:]
model = GPT(V)

def loss_on(d):
    starts = torch.randint(0, len(d) - block - 1, (32,))
    x = torch.stack([d[s:s+block] for s in starts])
    y = torch.stack([d[s+1:s+block+1] for s in starts])
    return F.cross_entropy(model(x).reshape(-1, V), y.reshape(-1))

opt = torch.optim.AdamW(model.parameters(), lr=0.003)
best = float("inf")
for step in range(3001):
    if step % 100 == 0:
        with torch.no_grad():
            test = sum(loss_on(test_data).item() for _ in range(10)) / 10
        print(step, "test per token", round(test, 2), "per character", round(test / per_token, 2))
        if test < best:
            best = test
            torch.save(model.state_dict(), "model.pt")
    loss = loss_on(train_data)
    opt.zero_grad()
    loss.backward()
    opt.step()

model.load_state_dict(torch.load("model.pt"))
context = torch.tensor([tok.encode("the king")])
with torch.no_grad():
    for _ in range(150):
        scores = model(context[:, -block:])[0, -1]
        nxt = torch.multinomial(F.softmax(scores / 0.8, dim=0), 1).view(1, 1)
        context = torch.cat([context, nxt], dim=1)
print(tok.decode(context[0].tolist()))