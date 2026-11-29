"""Figures for Chapter 11."""
import sys

import matplotlib.pyplot as plt
import torch
import torch.nn.functional as F
from torchvision import datasets

sys.path.insert(0, "chapters")
from cnn import Net  # noqa: E402
from style import ACCENT, MUTED, TEAL, WIDTH, bare, save  # noqa: E402

test = datasets.MNIST("data", train=False, download=True)
Xt = (test.data.float() / 255).unsqueeze(1)
Yt = test.targets
model = Net()
model.load_state_dict(torch.load("weights/cnn.pt"))
model.eval()
with torch.no_grad():
    Lt = model(Xt)
P = torch.softmax(Lt, dim=1)
losses = F.cross_entropy(Lt, Yt, reduction="none")

# 11.1 The digit the network gets wrong, and its probabilities.
fig = plt.figure(figsize=(4.9, 1.85))
a_img = fig.add_axes([0.01, 0.03, 0.36, 0.94])
a_img.imshow(Xt[406, 0], vmin=0, vmax=1)
bare(a_img)
ax = fig.add_axes([0.5, 0.24, 0.48, 0.66])
p = P[406]
colors = [TEAL if d == 5 else ACCENT if d == 9 else "#9aa5ad" for d in range(10)]
ax.bar(range(10), p, color=colors, width=0.7)
ax.set_xticks(range(10))
ax.tick_params(axis="x", length=0)
ax.set_ylim(0, 1.08)
ax.set_yticks([0, 0.5, 1])
ax.set_xlabel("class")
ax.set_ylabel("probability")
ax.text(9, p[9].item() + 0.02, f"{p[9].item():.4f}", ha="center", va="bottom", fontsize=6.3, color=ACCENT)
ax.text(5, p[5].item() + 0.02, f"{p[5].item():.4f}", ha="center", va="bottom", fontsize=6.3, color=TEAL)
save(fig, "ch11-wrong.png")

# 11.2 The loss as a function of the probability given to the correct class.
q = torch.linspace(0.0008, 1, 500)
fig, ax = plt.subplots(figsize=(3.9, 2.25))
ax.plot(q, -torch.log(q), color=ACCENT, lw=1.3)
for prob, name, dx, dy in ((0.0478, "image 406\n3.04", 8, 0), (0.5, "a coin flip\n0.69", 6, 8), (0.9999, "our 7\n0.0001", -8, 16)):
    y = -torch.log(torch.tensor(prob)).item()
    ax.plot([prob], [y], "o", color=TEAL, ms=3.2)
    ax.annotate(name, (prob, y), textcoords="offset points", xytext=(dx, dy), fontsize=6.3, color=TEAL,
                ha="left" if dx > 0 else "right", va="center")
ax.set_xlabel("probability given to the correct class")
ax.set_ylabel("loss  −log p")
ax.set_xticks([0, 0.25, 0.5, 0.75, 1])
ax.set_ylim(0, 7.2)
fig.tight_layout(pad=0.4)
save(fig, "ch11-curve.png")

# 11.3 How the 10,000 losses are distributed.
fig, ax = plt.subplots(figsize=(4.3, 1.9))
bins = [0, 0.01, 0.1, 0.5, 1, 2, 3, 4, 5, 6, 8]
counts = [int(((losses >= lo) & (losses < hi)).sum()) for lo, hi in zip(bins[:-1], bins[1:])]
labels = ["< 0.01", "0.01–0.1", "0.1–0.5", "0.5–1", "1–2", "2–3", "3–4", "4–5", "5–6", "6+"]
ax.bar(range(len(counts)), counts, color=[TEAL] * 3 + [ACCENT] * 7, width=0.75)
ax.set_yscale("log")
ax.set_xticks(range(len(counts)), labels, rotation=35, ha="right")
ax.tick_params(axis="x", length=0)
for i, c in enumerate(counts):
    ax.text(i, c * 1.15, f"{c:,}", ha="center", va="bottom", fontsize=6.2, color=MUTED)
ax.set_ylim(1, 40000)
ax.set_ylabel("test images")
ax.set_xlabel("loss")
fig.tight_layout(pad=0.4)
save(fig, "ch11-spread.png")
print(counts, sum(counts))

# 11.4 The eight test images with the highest loss.
top = losses.topk(8).indices.tolist()
pred = Lt.argmax(dim=1)
fig, ax = plt.subplots(1, 8, figsize=(WIDTH, 1.2))
for a_, i in zip(ax, top):
    a_.imshow(Xt[i, 0], vmin=0, vmax=1)
    a_.set_xlabel(f"{Yt[i].item()}, called {pred[i].item()}\nloss {losses[i].item():.2f}", labelpad=3, fontsize=6.3)
    bare(a_)
fig.tight_layout(pad=0.3, w_pad=0.6)
save(fig, "ch11-worst.png")
