"""Figures for Chapter 3."""
import matplotlib.pyplot as plt
import torch
from matplotlib.patches import Rectangle
from torchvision import datasets

from style import ACCENT, MUTED, RULE, TEAL, VIOLET, WIDTH, bare, diverging, grid, gray, save, save_html

test = datasets.MNIST("data", train=False, download=True)
f = test.data[0].float() / 255
v = f.flatten()
params = torch.load("weights/linear.pt")
W, b = params["weight"], params["bias"]
w7 = W[7]
products = v * w7
ROWS = {7: ACCENT, 8: TEAL, 9: VIOLET}

# 3.1 Flattening: the rows of the image laid end to end.
Wd, Hd = WIDTH, 2.3
fig = plt.figure(figsize=(Wd, Hd))
box = lambda l, bt, w, h: fig.add_axes([l / Wd, bt / Hd, w / Wd, h / Hd])
a_img, a_strip = box(2.3, 0.84, 1.42, 1.42), box(0.15, 0.4, 5.8, 0.2)
a_img.imshow(f, vmin=0, vmax=1)
for (r, c), y in zip(ROWS.items(), (4.5, 8, 11.5)):
    a_img.add_patch(Rectangle((-0.5, r - 0.5), 28, 1, fill=False, ec=c, lw=0.9))
    a_img.annotate(f"row {r}", xy=(27.5, r), xytext=(30.5, y), color=c, va="center", fontsize=6.5,
                   arrowprops=dict(arrowstyle="-", color=c, lw=0.6), annotation_clip=False)
bare(a_img)
a_strip.imshow(v.view(1, 784), vmin=0, vmax=1, aspect="auto")
for r, c in ROWS.items():
    a_strip.add_patch(Rectangle((28 * r - 0.5, -0.5), 28, 1, fill=False, ec=c, lw=0.9, clip_on=False))
    a_strip.text(28 * r + 14, -0.72, str(r), color=c, ha="center", va="bottom", fontsize=6.5)
a_strip.text(28 * 7 - 6, -0.72, "row", color=MUTED, ha="right", va="bottom", fontsize=6.5)
a_strip.set_yticks([])
a_strip.set_xticks([0, 196, 279, 783])
a_strip.tick_params(axis="x", length=2)
for sp in a_strip.spines.values():
    sp.set_visible(False)
fig.text(0.5, 0.02 / Hd, "f.flatten(): 784 values; pixel (row, column) is at index 28 × row + column", color=MUTED, fontsize=7,
         va="bottom", ha="center")
save(fig, "ch03-flatten.png")

# 3.2 Six pixels, six weights, six products.
cols = range(230, 236)
parts = [
    # drop the empty row-header column, so the six pixels sit over the six weights
    grid([v[230:236]], fmt="{:.4f}", color=gray, cls="wide", headers=True, rows=[""], cols=cols, label="pixels  v[230:236]").replace("<tr><th></th>", "<tr>"),
    grid([w7[230:236]], fmt="{:.4f}", color=lambda x: diverging(x, 0.35), cls="wide", headers=False, label="weights  w7[230:236]"),
    grid([products[230:236]], fmt="{:.4f}", color=lambda x: diverging(x, 0.35), cls="wide", headers=False, label="products"),
]
save_html('<div class="grid-stack">' + "".join(parts) + "</div>", "ch03-six.html")

# 3.3 The digit, the weights for 7, and their product.
fig, ax = plt.subplots(1, 3, figsize=(5.7, 2.35))
ax[0].imshow(f, vmin=0, vmax=1)
ax[0].set_title("pixels  v", color=MUTED)
m = 0.7
im1 = ax[1].imshow(w7.view(28, 28), cmap="RdBu_r", vmin=-m, vmax=m)
ax[1].set_title("weights for 7  w7", color=MUTED)
p = 0.35
im2 = ax[2].imshow(products.view(28, 28), cmap="RdBu_r", vmin=-p, vmax=p)
ax[2].set_title("products  v * w7", color=MUTED)
for a_ in ax:
    bare(a_)
fig.subplots_adjust(left=0.01, right=0.99, top=0.9, bottom=0.17, wspace=0.08)
for a_, im, lim in ((ax[1], im1, m), (ax[2], im2, p)):
    pos = a_.get_position()
    cax = fig.add_axes([pos.x0 + 0.03, 0.09, pos.width - 0.06, 0.025])
    cb = fig.colorbar(im, cax=cax, orientation="horizontal", ticks=[-lim, 0, lim])
    cb.outline.set_visible(False)
    cb.ax.tick_params(length=0, pad=2)
save(fig, "ch03-products.png")

# 3.4 The ten rows of W as images.
fig, ax = plt.subplots(1, 10, figsize=(WIDTH, 0.82))
for d in range(10):
    ax[d].imshow(W[d].view(28, 28), cmap="RdBu_r", vmin=-m, vmax=m)
    ax[d].set_xlabel(str(d), labelpad=2)
    bare(ax[d])
fig.tight_layout(pad=0.3, w_pad=0.5)
save(fig, "ch03-weights.png")

# 3.5 The ten scores.
scores = W @ v + b
fig, ax = plt.subplots(figsize=(4.6, 1.75))
colors = [ACCENT if d == 7 else "#9aa5ad" for d in range(10)]
ax.bar(range(10), scores, color=colors, width=0.7)
ax.axhline(0, color=MUTED, lw=0.5)
for d, s in enumerate(scores.tolist()):
    ax.text(d, s + (0.35 if s >= 0 else -0.35), f"{s:.2f}", ha="center", va="bottom" if s >= 0 else "top", fontsize=6.3,
            color=ACCENT if d == 7 else MUTED)
ax.set_xticks(range(10))
ax.set_ylim(-9, 11.5)
ax.set_yticks([-5, 0, 5, 10])
ax.set_xlabel("class")
ax.set_ylabel("score")
ax.spines["bottom"].set_visible(False)
ax.tick_params(axis="x", length=0)
fig.tight_layout(pad=0.4)
save(fig, "ch03-scores.png")

# 3.6 The first eight test digits the classifier gets wrong.
Xt = (test.data.float() / 255).flatten(start_dim=1)
pred = (Xt @ W.T + b).argmax(dim=1)
wrong = (pred != test.targets).nonzero().flatten()[:8]
assert wrong.tolist() == [8, 33, 63, 66, 77, 92, 124, 149]
fig, ax = plt.subplots(1, 8, figsize=(WIDTH, 1.08))
for a_, i in zip(ax, wrong.tolist()):
    a_.imshow(Xt[i].view(28, 28), vmin=0, vmax=1)
    a_.set_xlabel(f"{test.targets[i].item()}, scored as {pred[i].item()}", labelpad=3, fontsize=6.3)
    bare(a_)
fig.tight_layout(pad=0.3, w_pad=0.6)
save(fig, "ch03-mistakes.png")

# 3.7 The digit shifted right, and its products with the weights for 7. A roll of up to 6
# columns wraps only blank columns (the ink is in columns 6 to 21).
shifts = (0, 2, 4, 6)
fig, ax = plt.subplots(2, 4, figsize=(4.9, 2.95))
for n, shift in enumerate(shifts):
    moved = torch.roll(f, shifts=shift, dims=1)
    s = W @ moved.flatten() + b
    ax[0, n].imshow(moved, vmin=0, vmax=1)
    ax[0, n].set_title(f"shift {shift}", color=MUTED)
    ax[1, n].imshow((moved * w7.view(28, 28)), cmap="RdBu_r", vmin=-p, vmax=p)
    ax[1, n].set_xlabel(f"score for 7: {s[7].item():.2f}\nanswer: {s.argmax().item()}", labelpad=3,
                        color=ACCENT if s.argmax().item() != 7 else MUTED)
    bare(ax[0, n])
    bare(ax[1, n])
fig.subplots_adjust(left=0.01, right=0.99, top=0.93, bottom=0.13, wspace=0.07, hspace=0.05)
save(fig, "ch03-shift.png")
