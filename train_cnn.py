"""Trains the convolutional network of Parts II and III.

Writes weights/cnn.pt (the trained parameters), weights/cnn-init.pt (the parameters before
the first step) and weights/cnn-history.pt (the loss at every step, the test accuracy after
every epoch, and snapshots of the first layer's filters), which Chapter 14 draws.

The book loads the shipped files, so you do not need to run this. If you do, expect weights
that differ from the shipped ones in their last digits: training is not bit-for-bit
reproducible across machines. Chapter 14 explains every line.

    python train_cnn.py [seed]
"""
import sys

import torch
import torch.nn.functional as F
from torchvision import datasets

from chapters.cnn import Net

# Seed 3 was picked from seeds 0 to 3 because its first-layer filters are the most varied
# (two edge detectors, two blurs, a background detector), which makes Chapter 7 clearer.
# All four seeds reach 97.8 to 98.4 percent test accuracy.
SEED = int(sys.argv[1]) if len(sys.argv) > 1 else 3
EPOCHS, BATCH, LR = 8, 64, 0.05
SNAPSHOTS = [0, 10, 30, 100, 300, 1000, 3000, 7504]  # steps at which conv1's filters are saved

torch.manual_seed(SEED)
train = datasets.MNIST("data", train=True, download=True)
test = datasets.MNIST("data", train=False, download=True)
X, Y = (train.data.float() / 255).unsqueeze(1), train.targets
Xt, Yt = (test.data.float() / 255).unsqueeze(1), test.targets

model = Net()
init = {k: v.clone() for k, v in model.state_dict().items()}
losses, accuracy, filters, step = [], [], {}, 0
# @listing loop
opt = torch.optim.SGD(model.parameters(), lr=LR)
for epoch in range(EPOCHS):
    order = torch.randperm(len(X))
    for i in range(0, len(X), BATCH):
        # @hide
        if step in SNAPSHOTS:
            filters[step] = model.conv1.weight.detach().clone()
        # @show
        idx = order[i : i + BATCH]
        loss = F.cross_entropy(model(X[idx]), Y[idx])
        opt.zero_grad()
        loss.backward()
        opt.step()
        losses.append(loss.item())
        step += 1
    with torch.no_grad():
        accuracy.append((model(Xt).argmax(dim=1) == Yt).float().mean().item())
# @end
    print(f"epoch {epoch + 1}: {step} steps, last loss {losses[-1]:.3f}, test accuracy {accuracy[-1]:.4f}")
filters[step] = model.conv1.weight.detach().clone()

suffix = "" if len(sys.argv) < 2 else f"-seed{SEED}"
torch.save(model.state_dict(), f"weights/cnn{suffix}.pt")
if not suffix:
    torch.save(init, "weights/cnn-init.pt")
    torch.save({"loss": torch.tensor(losses), "accuracy": torch.tensor(accuracy), "filters": filters}, "weights/cnn-history.pt")
