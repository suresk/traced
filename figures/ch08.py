"""Figures for Chapter 8."""
import matplotlib.pyplot as plt
import torch
import torch.nn.functional as F
from torchvision import datasets

from style import ACCENT, MUTED, TEAL, WIDTH, bare, diverging, grid, gray, row, save, save_html

test = datasets.MNIST("data", train=False, download=True)
f = test.data[0].float() / 255
x = f.view(1, 1, 28, 28)
params = torch.load("weights/cnn.pt")
W1, b1 = params["conv1.weight"], params["conv1.bias"]
a1 = F.conv2d(x, W1, b1)
r1 = F.relu(a1)
h1 = F.max_pool2d(r1, 2)
LIM = 3.0

# 8.1 The function, with the eight responses at (8, 7) before and after.
fig, ax = plt.subplots(figsize=(3.3, 2.1))
z = torch.linspace(-2.6, 3.6, 200)
ax.plot(z, F.relu(z), color=ACCENT, lw=1.4)
ax.plot(z, z, color=MUTED, lw=0.5, ls=":")
before = a1[0, :, 8, 7]
ax.plot(before, F.relu(before), "o", color=TEAL, ms=3.2, zorder=3)
for c in (2, 6, 7):
    v = before[c].item()
    ax.annotate(f"filter {c}", (v, max(v, 0)), textcoords="offset points", xytext=(0, 6), ha="center", fontsize=6.2, color=TEAL)
ax.axhline(0, color=MUTED, lw=0.4)
ax.axvline(0, color=MUTED, lw=0.4)
ax.set_xlabel("value before")
ax.set_ylabel("value after")
ax.set_xticks([-2, 0, 2])
ax.set_yticks([0, 2])
for s in ("left", "bottom"):
    ax.spines[s].set_visible(False)
fig.tight_layout(pad=0.4)
save(fig, "ch08-relu.png")

# 8.2 Two feature maps before and after ReLU.
fig, ax = plt.subplots(1, 4, figsize=(WIDTH, 1.78))
for a_, m, name in ((ax[0], a1[0, 2], "filter 2, before"), (ax[1], r1[0, 2], "filter 2, after ReLU"),
                    (ax[2], a1[0, 7], "filter 7, before"), (ax[3], r1[0, 7], "filter 7, after ReLU")):
    a_.imshow(m, cmap="RdBu_r", vmin=-LIM, vmax=LIM)
    a_.set_xlabel(name, color=MUTED, labelpad=4)
    bare(a_)
fig.subplots_adjust(left=0.005, right=0.995, top=0.99, bottom=0.13, wspace=0.06)
save(fig, "ch08-relu-maps.png")

# 8.3 Max pooling on a 6 x 6 region.
shade = lambda v: gray(v, 0, 2.6)
block = {(r, c) for r in (8, 9) for c in (6, 7)}
parts = [
    grid(r1[0, 2, 6:12, 4:10], fmt="{:.2f}", color=shade, cls="mid b2", rows=range(6, 12), cols=range(4, 10), mark=block,
         label="after ReLU, rows 6–11, columns 4–9"),
    "→",
    grid(h1[0, 2, 3:6, 2:5], fmt="{:.2f}", color=shade, cls="mid", rows=range(3, 6), cols=range(2, 5), mark={(4, 3)},
         label="after pooling, rows 3–5, columns 2–4"),
]
save_html(row(*parts), "ch08-pool.html")

# 8.4 Maps before and after pooling, at one scale.
Wd, Hd, px = 4.3, 1.42, 0.045
fig = plt.figure(figsize=(Wd, Hd))
left = 0.1
for m, name in ((r1[0, 2], "filter 2, 26 × 26"), (h1[0, 2], "pooled\n13 × 13"), (r1[0, 6], "filter 6, 26 × 26"), (h1[0, 6], "pooled\n13 × 13")):
    n = m.shape[0]
    a_ = fig.add_axes([left / Wd, (Hd - 0.03 - n * px) / Hd, n * px / Wd, n * px / Hd])
    a_.imshow(m, cmap="RdBu_r", vmin=-LIM, vmax=LIM)
    a_.set_xticks([])
    a_.set_yticks([])
    for sp in a_.spines.values():
        sp.set_color("#c4cad0")
        sp.set_visible(True)
    fig.text((left + n * px / 2) / Wd, (Hd - 0.10 - n * px) / Hd, name, ha="center", va="top", color=MUTED, fontsize=7)
    left += n * px + (0.14 if n == 26 else 0.38)
save(fig, "ch08-pool-maps.png")
