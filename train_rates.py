"""One epoch of training from the same starting weights with several learning rates, and once
with Adam. Writes weights/cnn-rates.pt: for each run, the loss at every step and the test
accuracy at the end. Chapter 14 draws it. Not bit-for-bit reproducible across machines.

    python train_rates.py
"""
import torch
import torch.nn.functional as F
from torchvision import datasets

from chapters.cnn import Net

train = datasets.MNIST("data", train=True, download=True)
test = datasets.MNIST("data", train=False, download=True)
X, Y = (train.data.float() / 255).unsqueeze(1), train.targets
Xt, Yt = (test.data.float() / 255).unsqueeze(1), test.targets
runs = {"sgd 0.005": ("sgd", 0.005), "sgd 0.05": ("sgd", 0.05), "sgd 0.5": ("sgd", 0.5), "sgd 2": ("sgd", 2.0), "adam 0.001": ("adam", 0.001)}
out = {}
for name, (kind, rate) in runs.items():
    torch.manual_seed(0)
    model = Net()
    model.load_state_dict(torch.load("weights/cnn-init.pt"))
    opt = torch.optim.SGD(model.parameters(), lr=rate) if kind == "sgd" else torch.optim.Adam(model.parameters(), lr=rate)
    order = torch.randperm(len(X))
    losses = []
    for i in range(0, len(X), 64):
        idx = order[i : i + 64]
        loss = F.cross_entropy(model(X[idx]), Y[idx])
        opt.zero_grad()
        loss.backward()
        opt.step()
        losses.append(loss.item())
    with torch.no_grad():
        acc = (model(Xt).argmax(dim=1) == Yt).float().mean().item()
        dead = int((F.relu(model.conv1(Xt[:1000])).amax(dim=(0, 2, 3)) == 0).sum())
    out[name] = {"loss": torch.tensor(losses), "accuracy": acc, "dead": dead}
    print(f"{name}: last loss {losses[-1]:.3f}, test accuracy {acc:.4f}, dead first-layer filters {dead}")
torch.save(out, "weights/cnn-rates.pt")
