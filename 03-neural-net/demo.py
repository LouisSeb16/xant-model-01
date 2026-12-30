import torch

w = torch.tensor(2.0, requires_grad=True)   # a weight: our guess
loss = (w * 3 - 12) ** 2                    # we want w * 3 to equal 12
loss.backward()                             # torch works out the slope
print(w.grad)                               # tensor(-36.)