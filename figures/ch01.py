"""Figures for Chapter 1."""
import matplotlib.pyplot as plt
import torch
from matplotlib.patches import Rectangle
from torchvision import datasets

from style import ACCENT, MUTED, TEAL, WIDTH, bare, grid, gray, save, save_html

test = datasets.MNIST("data", train=False, download=True)
x = test.data[0]
f = x.float() / 255

# 1.1 The digit as a display shows it, and with its 784 squares visible.
fig, ax = plt.subplots(1, 2, figsize=(5.0, 2.7))
ax[0].imshow(x, interpolation="bicubic", vmin=0, vmax=255)
ax[0].set_xlabel("enlarged with smoothing", color=MUTED, labelpad=5)
ax[1].imshow(x, vmin=0, vmax=255)
for k in range(29):
    ax[1].axhline(k - 0.5, color="#3a3f44", lw=0.25)
    ax[1].axvline(k - 0.5, color="#3a3f44", lw=0.25)
ax[1].add_patch(Rectangle((5.5, 6.5), 6, 3, fill=False, ec=ACCENT, lw=1.2))
ax[1].set_xlabel("one square per pixel", color=MUTED, labelpad=5)
for a_ in ax:
    bare(a_)
fig.subplots_adjust(left=0.01, right=0.99, top=0.99, bottom=0.09, wspace=0.08)
save(fig, "ch01-digit.png")

# 1.2 All 784 values.
mark = {(r, c) for r in range(7, 10) for c in range(6, 12)}
# The rows are set a little shorter than the shared style's, so the figure leaves room on its
# page for the text around it.
short = "<style>table.grid.digit td, table.grid.digit th { height: 10.5pt; }</style>\n"
save_html(short + grid(x, color=lambda v: gray(v, 0, 255), mark=mark, cls="digit"), "ch01-grid.html")

# 1.3 Row sums and column sums beside the digit. The axes are placed by hand (in inches)
# so that each bar lines up with its row or column of pixels.
rows, cols = f.sum(dim=1), f.sum(dim=0)
W, H = 3.6, 3.4
fig = plt.figure(figsize=(W, H))
box = lambda l, b, w, h: fig.add_axes([l / W, b / H, w / W, h / H])
a_img, a_row, a_col = box(0.3, 1.12, 2.2, 2.2), box(2.54, 1.12, 0.66, 2.2), box(0.3, 0.4, 2.2, 0.68)
a_img.imshow(f, vmin=0, vmax=1, aspect="auto")
bare(a_img)
a_row.barh(range(28), rows, color=ACCENT, height=0.8)
a_row.set_ylim(27.5, -0.5)
a_row.set_yticks([0, 8, 27], ["row 0", "row 8", "row 27"])
a_row.yaxis.tick_right()
a_row.tick_params(axis="y", length=0)
a_row.set_xticks([0, 5, 10])
a_row.spines["left"].set_visible(False)
a_col.bar(range(28), cols, color=TEAL, width=0.8)
a_col.set_xlim(-0.5, 27.5)
a_col.set_ylim(8.2, 0)
a_col.set_xticks([0, 13, 27], ["column 0", "13", "27"])
a_col.set_yticks([])
a_col.spines["bottom"].set_visible(False)
a_col.spines["left"].set_visible(False)
a_col.tick_params(axis="x", length=0)
fig.text(2.9 / W, 0.86 / H, "row totals\nf.sum(dim=1)", color=ACCENT, ha="center", va="top", fontsize=7.5)
fig.text(2.9 / W, 0.47 / H, "column totals\nf.sum(dim=0)", color=TEAL, ha="center", va="top", fontsize=7.5)
save(fig, "ch01-sums.png")

# 1.4 The hand-made image.
canvas = torch.zeros(28, 28)
canvas[4:24, 13:15] = 1.0
canvas[13:15, 4:24] = 0.5
fig, ax = plt.subplots(figsize=(1.9, 1.9))
ax.imshow(canvas, vmin=0, vmax=1)
bare(ax)
fig.tight_layout(pad=0.2)
save(fig, "ch01-plus.png")

# 1.5 The mean image of each digit.
fig, ax = plt.subplots(1, 10, figsize=(WIDTH, 0.82))
for d in range(10):
    m = (test.data[test.targets == d].float() / 255).mean(dim=0)
    ax[d].imshow(m, vmin=0, vmax=1)
    ax[d].set_xlabel(str(d), labelpad=2)
    bare(ax[d])
fig.tight_layout(pad=0.3, w_pad=0.5)
save(fig, "ch01-means.png")
