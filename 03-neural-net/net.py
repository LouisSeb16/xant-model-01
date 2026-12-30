import torch
import torch.nn.functional as F

text = open("data.txt", encoding="utf-8").read().lower()
chars = sorted(set(text))
to_id = {ch: i for i, ch in enumerate(chars)}
V = len(chars)                                       # vocabulary size

xs = torch.tensor([to_id[c] for c in text[:-1]])     # inputs: each character
ys = torch.tensor([to_id[c] for c in text[1:]])      # answers: the one after it

W = torch.randn((V, V), requires_grad=True)          # the weights, random at first

for step in range(200):
    scores = W[xs]                                   # one row of guesses per input
    loss = F.cross_entropy(scores, ys)               # how wrong? lower is better
    W.grad = None                                    # clear the last step's gradient
    loss.backward() 
    assert W.grad is not None          # backward() has just filled it in                                 # work out how to change each weight
    with torch.no_grad():
        W -= 50 * W.grad                             # nudge weights to reduce the loss
    if step % 20 == 0:                               # every 20th step
        print(step, loss.item())

i = to_id[text[0]]
output = text[0]
for _ in range(200):
    probs = F.softmax(W[i], dim=0)                   # scores -> probabilities
    i = int(torch.multinomial(probs, 1).item())           # pick one at random by probability
    output += chars[i]
print(output)