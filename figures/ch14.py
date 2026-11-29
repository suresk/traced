"""Figures for Chapter 14."""
import matplotlib.pyplot as plt
import torch

from style import ACCENT, GOLD, MUTED, TEAL, VIOLET, WIDTH, bare, save

history = torch.load("weights/cnn-history.pt")
losses = history["loss"]


def smooth(v, n=50):
    c = torch.cumsum(torch.cat([torch.zeros(1), v]), dim=0)
    return (c[n:] - c[:-n]) / n


# 14.1 The loss at every step, and the test accuracy after every epoch.
fig, ax = plt.subplots(1, 2, figsize=(WIDTH, 2.2), gridspec_kw={"width_ratios": [2.3, 1]})
ax[0].plot(range(len(losses)), losses, color="#e8b79f", lw=0.35)
ax[0].plot(range(49, len(losses)), smooth(losses), color=ACCENT, lw=1.1)
for e in range(1, 8):
    ax[0].axvline(938 * e, color="#c4cad0", lw=0.4, ls=":")
ax[0].set_yscale("log")
ax[0].set_ylim(0.0015, 3.2)
ax[0].set_xlabel("step")
ax[0].set_ylabel("loss on the batch")
ax[0].set_xticks([0, 938, 1876, 3752, 5628, 7504])
acc = history["accuracy"]
ax[1].plot(range(1, 9), acc * 100, "-o", color=TEAL, ms=3, lw=1.1)
ax[1].set_xlabel("epoch")
ax[1].set_ylabel("test accuracy, percent")
ax[1].set_xticks(range(1, 9))
ax[1].set_ylim(95.8, 98.8)
fig.tight_layout(pad=0.4, w_pad=1.6)
save(fig, "ch14-loss.png")

# 14.2 The first layer's eight filters at eight moments of training.
steps = list(history["filters"])
fig, ax = plt.subplots(len(steps), 8, figsize=(4.7, 4.15))
for r, step in enumerate(steps):
    w = history["filters"][step]
    for c in range(8):
        ax[r, c].imshow(w[c, 0], cmap="RdBu_r", vmin=-1.2, vmax=1.2)
        bare(ax[r, c])
        if r == 0:
            ax[r, c].set_title(f"filter {c}", color=MUTED, fontsize=6.4, pad=3)
    ax[r, 0].set_ylabel(f"step {step:,}", rotation=0, ha="right", va="center", fontsize=6.6, color=MUTED, labelpad=6)
fig.subplots_adjust(left=0.17, right=0.995, top=0.955, bottom=0.005, wspace=0.08, hspace=0.08)
save(fig, "ch14-filters.png")

# 14.3 One epoch at several learning rates.
rates = torch.load("weights/cnn-rates.pt")
styles = {"sgd 0.005": (GOLD, "SGD, rate 0.005"), "sgd 0.05": (ACCENT, "SGD, rate 0.05"), "sgd 0.5": (TEAL, "SGD, rate 0.5"),
          "sgd 2": ("#7a8790", "SGD, rate 2"), "adam 0.001": (VIOLET, "Adam, rate 0.001")}
fig, ax = plt.subplots(figsize=(5.5, 2.35))
for name, (color, label) in styles.items():
    s = smooth(rates[name]["loss"], 25)
    ax.plot(range(24, 24 + len(s)), s, color=color, lw=1.1, label=label)
ax.set_yscale("log")
ax.set_xlabel("step (one epoch)")
ax.set_ylabel("loss, averaged over 25 steps")
ax.set_ylim(0.06, 4)
order = ["sgd 2", "sgd 0.005", "sgd 0.05", "adam 0.001", "sgd 0.5"]  # top to bottom, as the curves end
handles, labels = ax.get_legend_handles_labels()
pick = [list(styles).index(k) for k in order]
ax.legend([handles[i] for i in pick], [labels[i] for i in pick], frameon=False, fontsize=6.6,
          loc="center left", bbox_to_anchor=(1.01, 0.5))
fig.tight_layout(pad=0.4)
save(fig, "ch14-rates.png")

# 14.4 A network that memorizes: 300 training images, and 5,000 it never trains on.
import sys  # noqa: E402

import torch.nn.functional as F  # noqa: E402
from torchvision import datasets  # noqa: E402

sys.path.insert(0, "chapters")
from cnn import Net  # noqa: E402

train = datasets.MNIST("data", train=True, download=True)
X, Y = (train.data.float() / 255).unsqueeze(1), train.targets
xs, ys, xv, yv = X[:300], Y[:300], X[55000:], Y[55000:]
small = Net()
small.load_state_dict(torch.load("weights/cnn-init.pt"))
opt = torch.optim.SGD(small.parameters(), lr=0.2)
at, seen, held = [], [], []
for step in range(201):
    if step % 5 == 0:
        with torch.no_grad():
            at.append(step)
            seen.append(F.cross_entropy(small(xs), ys).item())
            held.append(F.cross_entropy(small(xv), yv).item())
    loss = F.cross_entropy(small(xs), ys)
    opt.zero_grad()
    loss.backward()
    opt.step()
low = min(range(len(held)), key=held.__getitem__)
fig, ax = plt.subplots(figsize=(4.6, 2.3))
ax.plot(at, held, color=TEAL, lw=1.2)
ax.plot(at, seen, color=ACCENT, lw=1.2)
ax.plot([at[low]], [held[low]], "o", color=TEAL, ms=3.5)
ax.annotate(f"lowest, at step {at[low]}", (at[low], held[low]), xytext=(at[low] + 4, held[low] * 1.9),
            fontsize=6.4, color=TEAL, arrowprops={"arrowstyle": "-", "color": TEAL, "lw": 0.5})
ax.text(200, held[-1] * 1.25, "5,000 held-out images", color=TEAL, fontsize=6.6, ha="right")
ax.text(118, 0.05, "the 300 training images", color=ACCENT, fontsize=6.6, ha="left")
ax.set_yscale("log")
ax.set_ylim(0.004, 4)
ax.set_xlabel("step")
ax.set_ylabel("loss")
fig.tight_layout(pad=0.4)
save(fig, "ch14-memorize.png")
