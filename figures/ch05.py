"""Figures for Chapter 5."""
import matplotlib.pyplot as plt
import torch
from matplotlib.patches import Rectangle
from torchvision import datasets

from style import ACCENT, MUTED, TEAL, VIOLET, GOLD, bare, diverging, grid, gray, row, save, save_html

test = datasets.MNIST("data", train=False, download=True)
f = test.data[0].float() / 255
k = torch.tensor([[1.0, 1.0, 1.0], [0.0, 0.0, 0.0], [-1.0, -1.0, -1.0]])
params = torch.load("weights/cnn.pt")
k2, b2 = params["conv1.weight"][2, 0], params["conv1.bias"][2]

# 5.1 Patch times filter, element by element.
patch = f[8:11, 7:10]
parts = [
    grid(patch, fmt="{:.4f}", cls="big", rows=range(8, 11), cols=range(7, 10), label="patch"),
    "×",
    grid(k, fmt="{:+.0f}", color=lambda v: diverging(v, 1.4), cls="big", headers=False, label="filter"),
    "=",
    grid(patch * k, fmt="{:+.4f}", color=lambda v: diverging(v, 1.4), cls="big", headers=False, label="products"),
]
save_html(row(*parts), "ch05-products.html")

# 5.2 Five positions on the digit and the filter's response at each.
spots = [((8, 7), ACCENT, "a"), ((6, 7), TEAL, "b"), ((2, 2), "#b9c0c6", "c"), ((7, 7), GOLD, "d"), ((14, 15), VIOLET, "e")]
fig = plt.figure(figsize=(4.9, 2.7))
ax = fig.add_axes([0.01, 0.02, 0.53, 0.96])
ax.imshow(f, vmin=0, vmax=1)
for (r, c), color, name in spots:
    ax.add_patch(Rectangle((c - 0.5, r - 0.5), 3, 3, fill=False, ec=color, lw=1.1))
bare(ax)
# d overlaps a and b; label positions are set by hand
for ((r, c), color, name), (tx, ty) in zip(spots, [(11.2, 10.3), (11.2, 5.6), (1.0, 6.4), (4.4, 8.6), (13.2, 15.6)]):
    ax.text(tx, ty, name, color=color, fontsize=8, fontweight="bold", ha="center", va="center")
y = 0.86
for (r, c), color, name in spots:
    v = (f[r:r + 3, c:c + 3] * k).sum().item()
    fig.text(0.575, y, name, color=color, fontsize=8.5, fontweight="bold", va="center")
    fig.text(0.615, y, f"rows {r}–{r + 2}, columns {c}–{c + 2}", color=MUTED, fontsize=7, va="center")
    fig.text(0.985, y, f"{v:+.4f}".replace("-", "−"), color="#1d2329", fontsize=7.5, va="center", ha="right", family="monospace")
    y -= 0.13
save(fig, "ch05-spots.png")

# 5.3 The hand-made filter and the learned one.
parts = [
    grid(k, fmt="{:+.0f}", color=lambda v: diverging(v, 1.4), cls="big", headers=False, label="written by hand"),
    grid(k2, fmt="{:+.4f}", color=lambda v: diverging(v, 1.4), cls="big", headers=False, label="learned: filter 2 of conv1"),
]
# Shorter cells than the "big" grid's 25pt, so that the chapter's last exercise fits its page.
save_html(row(*parts).replace('<td style="', '<td style="height:16pt;'), "ch05-learned.html")
