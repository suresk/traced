"""Figures for Chapter 9."""
import matplotlib.pyplot as plt
import torch
import torch.nn.functional as F
from matplotlib.patches import Rectangle
from torchvision import datasets

from style import ACCENT, MUTED, TEAL, VIOLET, WIDTH, bare, save

test = datasets.MNIST("data", train=False, download=True)
f = test.data[0].float() / 255
params = torch.load("weights/cnn.pt")
W1, b1, W2, b2 = (params[n] for n in ("conv1.weight", "conv1.bias", "conv2.weight", "conv2.bias"))
x = f.view(1, 1, 28, 28)
r1 = F.relu(F.conv2d(x, W1, b1))
h1 = F.max_pool2d(r1, 2)
r2 = F.relu(F.conv2d(h1, W2, b2))
h2 = F.max_pool2d(r2, 2)


def features(image):
    a = F.max_pool2d(F.relu(F.conv2d(image.view(1, 1, 28, 28), W1, b1)), 2)
    return F.max_pool2d(F.relu(F.conv2d(a, W2, b2)), 2)


def box(ax, r0, c0, n, color=ACCENT, lw=1.1, ls="-"):
    ax.add_patch(Rectangle((c0 - 0.5, r0 - 0.5), n, n, fill=False, ec=color, lw=lw, ls=ls))


# 9.1 Walking back from one value to the pixels it depends on.
fig, ax = plt.subplots(1, 5, figsize=(WIDTH, 1.62))
steps = [
    (h2[0, 2], "after pool 2\n5 × 5, 1 value", 1, 1, 1, dict(cmap="gray", vmin=0, vmax=8)),
    (r2[0, 2], "after conv 2\n11 × 11, 2 × 2", 2, 2, 2, dict(cmap="gray", vmin=0, vmax=8)),
    (h1[0, 6], "after pool 1\n13 × 13, 4 × 4", 2, 2, 4, dict(cmap="gray", vmin=0, vmax=6)),
    (r1[0, 6], "after conv 1\n26 × 26, 8 × 8", 4, 4, 8, dict(cmap="gray", vmin=0, vmax=6)),
    (f, "the digit\n28 × 28, 10 × 10", 4, 4, 10, dict(cmap="gray", vmin=0, vmax=1)),
]
for a_, (m, name, r0, c0, n, kw) in zip(ax, steps):
    a_.imshow(m, **kw)
    box(a_, r0, c0, n)
    a_.set_xlabel(name, color=MUTED, labelpad=4, fontsize=6.6)
    bare(a_)
fig.subplots_adjust(left=0.005, right=0.995, top=0.99, bottom=0.2, wspace=0.07)
save(fig, "ch09-back.png")

# 9.2 The measured effect of flipping each pixel.
base = h2[0, 2, 1, 1]
change = torch.zeros(28, 28)
for r in range(28):
    for c in range(28):
        g = f.clone()
        g[r, c] = 1 - g[r, c]
        change[r, c] = features(g)[0, 2, 1, 1] - base
fig, ax = plt.subplots(1, 2, figsize=(4.5, 2.55))
ax[0].imshow(f, vmin=0, vmax=1)
ax[0].set_title("the digit", color=MUTED)
im = ax[1].imshow(change, cmap="RdBu_r", vmin=-1.1, vmax=1.1)
ax[1].set_title("change in the value", color=MUTED)
for a_ in ax:
    box(a_, 4, 4, 10, color=ACCENT if a_ is ax[0] else "#111111", ls="--", lw=0.9)
    box(a_, 6, 6, 8, color=ACCENT if a_ is ax[0] else "#111111")
    bare(a_)
fig.subplots_adjust(left=0.01, right=0.99, top=0.91, bottom=0.14, wspace=0.07)
pos = ax[1].get_position()
cax = fig.add_axes([pos.x0 + 0.04, 0.07, pos.width - 0.08, 0.022])
cb = fig.colorbar(im, cax=cax, orientation="horizontal", ticks=[-1, 0, 1])
cb.outline.set_visible(False)
cb.ax.tick_params(length=0, pad=2)
save(fig, "ch09-change.png")

# 9.3 The fields of three of the 25 positions, and the pixels no position reaches.
fig, ax = plt.subplots(figsize=(2.45, 2.45))
ax.imshow(f, vmin=0, vmax=1)
ax.add_patch(Rectangle((-0.5, 25.5), 28, 2, fc="#ffffff", alpha=0.28, ec="none"))
ax.add_patch(Rectangle((25.5, -0.5), 2, 26, fc="#ffffff", alpha=0.28, ec="none"))
for (i, j), color in (((1, 1), ACCENT), ((1, 2), "#3fb8c4"), ((4, 4), "#b08be0")):
    box(ax, 4 * i, 4 * j, 10, color=color, lw=1.2)
    ax.text(4 * j + 0.3, 4 * i + 9.0, f"({i}, {j})", color=color, fontsize=6.5, va="bottom", ha="left")
bare(ax)
fig.tight_layout(pad=0.2)
save(fig, "ch09-fields.png")
