"""Figures for Chapter 15."""
import sys

import matplotlib.pyplot as plt
import torch
import torch.nn.functional as F
from torch import nn
from torchvision import datasets

sys.path.insert(0, "chapters")
from cnn import Net  # noqa: E402
from style import ACCENT, MUTED, TEAL, WIDTH, bare, grid, save, save_html  # noqa: E402

test = datasets.MNIST("data", train=False, download=True)
Xt = (test.data.float() / 255).unsqueeze(1)
Yt = test.targets
model = Net()
model.load_state_dict(torch.load("weights/cnn.pt"))
model.eval()
linear = nn.Linear(784, 10)
linear.load_state_dict(torch.load("weights/linear.pt"))
with torch.no_grad():
    Lt = model(Xt)
pred = Lt.argmax(dim=1)

# 15.1 The confusion matrix.
C = torch.bincount(10 * Yt + pred, minlength=100).view(10, 10)


def color(v):
    if v == 0:
        return "#ffffff", "#c4cad0"
    if v > 100:
        return "#e6f1f1", "#0f6d75"
    t = min(1.0, v / 20)
    r, g, b = 255 - round(t * 61), 255 - round(t * 190), 255 - round(t * 243)
    return f"rgb({r},{g},{b})", ("#ffffff" if t > 0.55 else "#111111")


save_html(grid(C, fmt="{}", color=color, cls="mid", label="rows: the label · columns: the network's answer"), "ch15-confusion.html")


# 15.2 The image patches that most excite four second-layer features.
def features(images):
    h = F.max_pool2d(F.relu(model.conv1(images)), 2)
    return F.max_pool2d(F.relu(model.conv2(h)), 2)


with torch.no_grad():
    H = features(Xt[:2000])
channels = [2, 0, 5, 9]
fig, ax = plt.subplots(len(channels), 10, figsize=(WIDTH, 0.64 * len(channels) + 0.05))
for r, c in enumerate(channels):
    flat = H[:, c].flatten()
    order, seen, picks = flat.argsort(descending=True).tolist(), set(), []
    for k in order:  # one patch per image, so ten different digits
        n = k // 25
        if n not in seen:
            seen.add(n)
            picks.append(k)
        if len(picks) == 10:
            break
    for a_, k in zip(ax[r], picks):
        n, i, j = k // 25, k % 25 // 5, k % 5
        a_.imshow(Xt[n, 0, 4 * i:4 * i + 10, 4 * j:4 * j + 10], vmin=0, vmax=1)
        bare(a_)
    ax[r, 0].set_ylabel(f"channel {c}", rotation=0, ha="right", va="center", fontsize=6.6, color=MUTED, labelpad=5)  # second layer
fig.subplots_adjust(left=0.105, right=0.998, top=0.995, bottom=0.005, wspace=0.07, hspace=0.07)
save(fig, "ch15-patches.png")

# 15.3 Accuracy on the test set as every digit is moved sideways.
shifts = list(range(-6, 7))
acc_c, acc_l = [], []
with torch.no_grad():
    for dx in shifts:
        moved = F.pad(Xt, (8, 8, 0, 0))[:, :, :, 8 - dx:36 - dx]
        acc_c.append((model(moved).argmax(dim=1) == Yt).float().mean().item() * 100)
        acc_l.append((linear(moved.flatten(start_dim=1)).argmax(dim=1) == Yt).float().mean().item() * 100)
fig, ax = plt.subplots(figsize=(4.0, 1.9))  # small enough to sit under its listing's table
ax.plot(shifts, acc_c, "-o", color=ACCENT, ms=3, lw=1.2, label="convolutional network")
ax.plot(shifts, acc_l, "-o", color=TEAL, ms=3, lw=1.2, label="linear classifier")
ax.axhline(10, color=MUTED, lw=0.4, ls=":")
ax.text(0, 3.2, "guessing: 10 percent", fontsize=6, color=MUTED, ha="center")
ax.set_xlabel("columns every test digit is moved (negative is left, positive is right)")
ax.set_ylabel("test accuracy, percent")
ax.set_ylim(0, 104)
ax.set_xticks(range(-6, 7, 2))
ax.text(3.35, 84, "convolutional network", fontsize=6.6, color=ACCENT)
ax.text(0, 50, "linear\nclassifier", fontsize=6.6, color=TEAL, ha="center", va="center")
fig.tight_layout(pad=0.4)
save(fig, "ch15-shift.png")

# 15.4 Sixteen of the 164 mistakes.
wrong = (pred != Yt).nonzero().flatten()[:16].tolist()
fig, ax = plt.subplots(2, 8, figsize=(WIDTH, 2.05))
for a_, i in zip(ax.flat, wrong):
    a_.imshow(Xt[i, 0], vmin=0, vmax=1)
    a_.set_xlabel(f"{Yt[i].item()}, called {pred[i].item()}", labelpad=3, fontsize=6.3)
    bare(a_)
fig.tight_layout(pad=0.3, w_pad=0.6, h_pad=0.8)
save(fig, "ch15-mistakes.png")
