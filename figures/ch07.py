"""Figures for Chapter 7."""
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn.functional as F
from matplotlib.patches import Rectangle
from PIL import Image
from torchvision import datasets
from torchvision.transforms import functional as TF

from style import ACCENT, MUTED, WIDTH, bare, diverging, grid, gray, row, save, save_html

test = datasets.MNIST("data", train=False, download=True)
f = test.data[0].float() / 255
x = f.view(1, 1, 28, 28)
params = torch.load("weights/cnn.pt")
W1, b1, W2, b2 = (params[n] for n in ("conv1.weight", "conv1.bias", "conv2.weight", "conv2.bias"))
a1 = F.conv2d(x, W1, b1)
h1 = F.max_pool2d(F.relu(a1), 2)

# 7.1 The eight filters as numbers.
rows = []
for r in range(2):
    rows.append(row(*[grid(W1[c, 0], fmt="{:+.2f}", color=lambda v: diverging(v, 1.2), cls="mid", headers=False,
                           label=f"filter {c} · bias {b1[c].item():+.2f}") for c in range(4 * r, 4 * r + 4)]))
save_html('<div class="grid-stack" style="gap:12pt">' + "".join(rows) + "</div>", "ch07-filters.html")

# 7.2 The eight feature maps.
LIM = 3.0
fig, ax = plt.subplots(2, 4, figsize=(4.2, 2.6))
for c, a_ in enumerate(ax.flat):
    im = a_.imshow(a1[0, c], cmap="RdBu_r", vmin=-LIM, vmax=LIM)
    a_.set_title(f"filter {c}", color=MUTED, pad=3)
    bare(a_)
fig.subplots_adjust(left=0.01, right=0.99, top=0.94, bottom=0.11, wspace=0.06, hspace=0.24)
cax = fig.add_axes([0.3, 0.05, 0.4, 0.018])
cb = fig.colorbar(im, cax=cax, orientation="horizontal", ticks=[-LIM, 0, LIM])
cb.outline.set_visible(False)
cb.ax.tick_params(length=0, pad=2)
save(fig, "ch07-maps.png")

# 7.3 A red-minus-green filter on the photograph.
small = Image.open("images/strawberries.jpg").resize((56, 56), Image.BOX)
t = TF.to_tensor(small).unsqueeze(0)
kc = torch.zeros(1, 3, 3, 3)
kc[0, 0], kc[0, 1] = 1 / 9, -1 / 9
m = F.conv2d(t, kc)[0, 0]
fig, ax = plt.subplots(1, 2, figsize=(4.2, 2.35))
ax[0].imshow(np.array(small))
ax[0].set_title("the photograph, 56 × 56", color=MUTED)
im = ax[1].imshow(m, cmap="RdBu_r", vmin=-0.9, vmax=0.9)
ax[1].set_title("red minus green, 54 × 54", color=MUTED)
for a_ in ax:
    bare(a_)
fig.subplots_adjust(left=0.01, right=0.99, top=0.9, bottom=0.14, wspace=0.07)
pos = ax[1].get_position()
cax = fig.add_axes([pos.x0 + 0.04, 0.07, pos.width - 0.08, 0.022])
cb = fig.colorbar(im, cax=cax, orientation="horizontal", ticks=[-0.9, 0, 0.9])
cb.outline.set_visible(False)
cb.ax.tick_params(length=0, pad=2)
save(fig, "ch07-color.png")

# 7.4 One output of the second layer: eight windows, eight slices of the filter, eight partial sums.
window, filt = h1[0, :, 3:6, 3:6], W2[2]
parts = (window * filt).sum(dim=(1, 2))
blocks = []
for c in range(8):
    blocks.append(
        '<div class="chan"><span class="chan-n" style="width:34pt">input<br>channel ' + str(c) + "</span>"
        + grid(window[c], fmt="{:.2f}", color=lambda v: gray(v, 0, 4.5), cls="sm", headers=False)
        + '<span class="grid-op sm">×</span>'
        + grid(filt[c], fmt="{:+.2f}", color=lambda v: diverging(v, 0.45), cls="sm", headers=False)
        + f'<span class="chan-sum" style="width:auto;white-space:nowrap">= {parts[c].item():+.4f}</span></div>')
total = f'<p class="chan-total">sum of the eight {parts.sum().item():+.4f} &nbsp;·&nbsp; bias {b2[2].item():+.4f} &nbsp;·&nbsp; output {(parts.sum() + b2[2]).item():.4f}</p>'
save_html('<div class="chan-grid">' + "".join(blocks) + "</div>" + total, "ch07-block.html")
