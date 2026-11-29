"""Trains the linear classifier of Chapters 3 and 4 and writes weights/linear.pt.

The book loads the shipped file, so you do not need to run this. If you do, expect weights
that differ from the shipped ones in their last digits: training is not bit-for-bit
reproducible across machines. Part III explains every line.

    python train_linear.py
"""
import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision import datasets

torch.manual_seed(0)
train = datasets.MNIST("data", train=True, download=True)
test = datasets.MNIST("data", train=False, download=True)
X, Y = (train.data.float() / 255).flatten(1), train.targets
Xt, Yt = (test.data.float() / 255).flatten(1), test.targets

model = nn.Linear(784, 10)
nn.init.zeros_(model.weight)
nn.init.zeros_(model.bias)
opt = torch.optim.SGD(model.parameters(), lr=0.1, weight_decay=1e-3)
for epoch in range(10):
    order = torch.randperm(len(X))
    for i in range(0, len(X), 64):
        idx = order[i : i + 64]
        loss = F.cross_entropy(model(X[idx]), Y[idx])
        opt.zero_grad()
        loss.backward()
        opt.step()
    with torch.no_grad():
        acc = (model(Xt).argmax(dim=1) == Yt).float().mean().item()
    print(f"epoch {epoch}: loss {loss.item():.3f}, test accuracy {acc:.4f}")

torch.save(model.state_dict(), "weights/linear.pt")
