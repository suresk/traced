"""Figures for Chapter 6."""
import matplotlib.pyplot as plt
import torch
import torch.nn.functional as F
from matplotlib.patches import Rectangle
from torchvision import datasets

from style import ACCENT, MUTED, TEAL, WIDTH, bare, diverging, grid, gray, row, save, save_html

test = datasets.MNIST("data", train=False, download=True)
f = test.data[0].float() / 255
k = torch.tensor([[1.0, 1.0, 1.0], [0.0, 0.0, 0.0], [-1.0, -1.0, -1.0]])
x, w = f.view(1, 1, 28, 28), k.view(1, 1, 3, 3)
y = F.conv2d(x, w)[0, 0]
LIM = 3.0


def colorbar(fig, ax, im, lim, y0=0.07):
    pos = ax.get_position()
    cax = fig.add_axes([pos.x0 + 0.04, y0, pos.width - 0.08, 0.022])
    cb = fig.colorbar(im, cax=cax, orientation="horizontal", ticks=[-lim, 0, lim])
    cb.outline.set_visible(False)
    cb.ax.tick_params(length=0, pad=2)


# 6.1 The digit and its feature map.
fig, ax = plt.subplots(1, 2, figsize=(4.6, 2.62))
ax[0].imshow(f, vmin=0, vmax=1)
ax[0].add_patch(Rectangle((6.5, 7.5), 3, 3, fill=False, ec=ACCENT, lw=1.0))
ax[0].set_title("the digit, 28 × 28", color=MUTED)
im = ax[1].imshow(y, cmap="RdBu_r", vmin=-LIM, vmax=LIM)
ax[1].add_patch(Rectangle((6.5, 7.5), 1, 1, fill=False, ec="#111111", lw=1.0))
ax[1].set_title("the feature map, 26 × 26", color=MUTED)
for a_ in ax:
    bare(a_)
fig.subplots_adjust(left=0.01, right=0.99, top=0.91, bottom=0.15, wspace=0.07)
colorbar(fig, ax[1], im, LIM)
save(fig, "ch06-map.png")

# 6.2 A region of the image and the outputs computed from it.
win = {(r, c) for r in range(8, 11) for c in range(7, 10)}
parts = [
    grid(f[5:13, 5:12], fmt="{:.2f}", cls="mid", rows=range(5, 13), cols=range(5, 12), mark=win, label="image f, rows 5–12, columns 5–11"),
    grid(y[5:11, 5:10], fmt="{:+.2f}", color=lambda v: diverging(v, LIM), cls="mid", rows=range(5, 11), cols=range(5, 10),
         mark={(8, 7)}, label="output, rows 5–10, columns 5–9"),
]
save_html(row(*parts), "ch06-region.html")

# 6.5 No padding, padding 1, stride 2, drawn at one scale.
yp = F.conv2d(x, w, padding=1)[0, 0]
ys = F.conv2d(x, w, stride=2)[0, 0]
Wd, Hd, px = WIDTH, 2.25, 0.062
fig = plt.figure(figsize=(Wd, Hd))
left = 0.25
for m, name in ((y, "no padding, stride 1\n26 × 26"), (yp, "padding=1\n28 × 28"), (ys, "stride=2\n13 × 13")):
    n = m.shape[0]
    a_ = fig.add_axes([left / Wd, (Hd - 0.12 - n * px) / Hd, n * px / Wd, n * px / Hd])
    a_.imshow(m, cmap="RdBu_r", vmin=-LIM, vmax=LIM)
    for sp in a_.spines.values():
        sp.set_visible(True)
        sp.set_color("#c4cad0")
    a_.set_xticks([])
    a_.set_yticks([])
    fig.text((left + n * px / 2) / Wd, (Hd - 0.2 - n * px) / Hd, name, ha="center", va="top", color=MUTED, fontsize=7)
    left += n * px + 0.35
save(fig, "ch06-sizes.png")

# 6.4 Shift the digit, and the feature map shifts with it.
moved = torch.roll(f, shifts=2, dims=1)
ym = F.conv2d(moved.view(1, 1, 28, 28), w)[0, 0]
fig, ax = plt.subplots(1, 4, figsize=(WIDTH, 1.72))
for a_, m, name, kw in ((ax[0], f, "digit", {}), (ax[1], y, "its feature map", dict(cmap="RdBu_r", vmin=-LIM)),
                        (ax[2], moved, "digit moved 2 columns", {}), (ax[3], ym, "its feature map", dict(cmap="RdBu_r", vmin=-LIM))):
    a_.imshow(m, vmax=LIM if kw else 1, **({"vmin": 0} if not kw else {}), **kw)
    a_.set_xlabel(name, color=MUTED, labelpad=4)
    bare(a_)
    a_.axvline(13.5 if not kw else 12.5, color="#8a949c", lw=0.4, ls=":")
fig.subplots_adjust(left=0.005, right=0.995, top=0.99, bottom=0.13, wspace=0.06)
save(fig, "ch06-shift.png")

# 6.3 The hand-made filter's map and the learned filter's.
params = torch.load("weights/cnn.pt")
y2 = F.conv2d(x, params["conv1.weight"][2:3], params["conv1.bias"][2:3])[0, 0]
fig, ax = plt.subplots(1, 2, figsize=(4.0, 2.3))
for a_, m, name in ((ax[0], y, "filter written by hand"), (ax[1], y2, "first-layer filter 2 (learned)")):
    im = a_.imshow(m, cmap="RdBu_r", vmin=-LIM, vmax=LIM)
    a_.set_title(name, color=MUTED)
    bare(a_)
fig.subplots_adjust(left=0.01, right=0.99, top=0.9, bottom=0.03, wspace=0.07)
save(fig, "ch06-learned.png")
