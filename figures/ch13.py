"""Figures for Chapter 13."""
import sys

import matplotlib.pyplot as plt
import torch
import torch.nn.functional as F
from matplotlib.patches import FancyBboxPatch
from torchvision import datasets

sys.path.insert(0, "chapters")
from cnn import Net  # noqa: E402
from style import ACCENT, MUTED, TEAL, WIDTH, bare, save  # noqa: E402

test = datasets.MNIST("data", train=False, download=True)
x = (test.data[406:407].float() / 255).unsqueeze(1)
y = test.targets[406:407]
model = Net()
model.load_state_dict(torch.load("weights/cnn.pt"))
a1 = model.conv1(x)
a1.retain_grad()
h1 = F.max_pool2d(F.relu(a1), 2)
h2 = F.max_pool2d(F.relu(model.conv2(h1)), 2)
loss = F.cross_entropy(model.fc(h2.flatten(start_dim=1)), y)
loss.backward()

# 13.1 The chain from one weight to the loss, and the gradients that come back. The same
# drawing, smaller and with the links already walked in gray, is the progress strip.
NODES = [("w", "one weight"), ("a1", "[1, 8, 26, 26]"), ("r1", "[1, 8, 26, 26]"), ("h1", "[1, 8, 13, 13]"),
         ("a2", "[1, 16, 11, 11]"), ("r2", "[1, 16, 11, 11]"), ("h2", "[1, 16, 5, 5]"), ("z", "[1, 10]"), ("loss", "one number")]
OPS = ["conv 1", "ReLU", "pool", "conv 2", "ReLU", "pool", "linear", "cross-\nentropy"]
GRAY, FILL = "#9aa5ad", "#e9edf0"


def chain(name, now=None):
    """The whole chain (now=None), or a strip in which the links in `now` are the current ones."""
    strip = now is not None
    Wd, Hd = WIDTH, (0.92 if strip else 1.42)
    fig = plt.figure(figsize=(Wd, Hd))
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_xlim(0, Wd)
    ax.set_ylim(0, Hd)
    ax.axis("off")
    n, bw, bh = len(NODES), 0.44, 0.34
    gap = (Wd - 0.16 - n * bw) / (n - 1)
    xs = [0.08 + i * (bw + gap) for i in range(n)]
    yc = 0.4 if strip else 0.62
    done = set(range(max(now) + 1, n - 1)) if strip else set()
    for i, ((label, shape), x0) in enumerate(zip(NODES, xs)):
        have = strip and i > max(now)  # the gradient here has already been computed
        edge = ACCENT if (not strip and label in ("w", "loss")) else GRAY
        ax.add_patch(FancyBboxPatch((x0, yc - bh / 2), bw, bh, boxstyle="round,pad=0.01,rounding_size=0.04",
                                    fc=FILL if have else "white", ec=edge, lw=0.9))
        ax.text(x0 + bw / 2, yc, label, ha="center", va="center", fontsize=8, fontweight="bold", color=MUTED if have else "#1d2329")
        if not strip:
            ax.text(x0 + bw / 2, yc - bh / 2 - 0.07, shape, ha="center", va="top", fontsize=4.9, color=MUTED, family="monospace")
    for i, op in enumerate(OPS):
        x1, x2 = xs[i] + bw + 0.02, xs[i + 1] - 0.02
        current = strip and i in now
        if strip:
            if i in done or current:
                ax.annotate("", xy=(x1, yc), xytext=(x2, yc),
                            arrowprops=dict(arrowstyle="-|>", color=ACCENT if current else GRAY, lw=1.3 if current else 0.7, mutation_scale=7 if current else 6))
        else:
            ax.annotate("", xy=(x2, yc + 0.07), xytext=(x1, yc + 0.07), arrowprops=dict(arrowstyle="-|>", color="#1d2329", lw=0.7, mutation_scale=6))
            ax.annotate("", xy=(x1, yc - 0.07), xytext=(x2, yc - 0.07), arrowprops=dict(arrowstyle="-|>", color=ACCENT, lw=0.7, mutation_scale=6))
        color = ACCENT if current else GRAY if (strip and i in done) else "#1d2329" if not strip else MUTED
        ax.text((x1 + x2) / 2, yc + 0.26, op, ha="center", va="bottom", fontsize=5.8, color=color, linespacing=0.9,
                fontweight="bold" if current else "normal")
    if not strip:
        ax.text(Wd / 2, Hd - 0.06, "forward: each value is computed from the one before", ha="center", va="top", fontsize=6.8, color="#1d2329")
        ax.text(Wd / 2, 0.15, "backward: each gradient is computed from the one after", ha="center", va="top", fontsize=6.8, color=ACCENT)
    save(fig, name)


chain("ch13-chain.png")
chain("ch13-strip-1.png", now={4, 5})     # the second pooling and ReLU
chain("ch13-strip-2.png", now={1, 2, 3})  # the second convolution, first pooling, first ReLU
chain("ch13-strip-3.png", now={0})        # the first convolution

# 13.2 The last link: gradient arriving at filter 7's outputs, the pixels, their product.
arriving = a1.grad[0, 7]
pixels = x[0, 0, 2:28, 2:28]
product = arriving * pixels
fig, ax = plt.subplots(1, 3, figsize=(5.7, 2.35))
lim = 0.3
im0 = ax[0].imshow(arriving, cmap="RdBu_r", vmin=-lim, vmax=lim)
ax[0].set_title("gradient arriving  a1.grad[0, 7]", color=MUTED)
ax[1].imshow(pixels, vmin=0, vmax=1)
ax[1].set_title("pixels  x[0, 0, 2:28, 2:28]", color=MUTED)
im2 = ax[2].imshow(product, cmap="RdBu_r", vmin=-lim, vmax=lim)
ax[2].set_title("their product", color=MUTED)
for a_ in ax:
    bare(a_)
    a_.add_patch(plt.Rectangle((12 - 0.5, 10 - 0.5), 1, 1, fill=False, ec=TEAL, lw=1.1))  # the traced position (10, 12)
fig.subplots_adjust(left=0.01, right=0.99, top=0.9, bottom=0.17, wspace=0.08)
for a_, im in ((ax[0], im0), (ax[2], im2)):
    pos = a_.get_position()
    cax = fig.add_axes([pos.x0 + 0.03, 0.09, pos.width - 0.06, 0.025])
    cb = fig.colorbar(im, cax=cax, orientation="horizontal", ticks=[-lim, 0, lim])
    cb.outline.set_visible(False)
    cb.ax.tick_params(length=0, pad=2)
save(fig, "ch13-weight.png")
print("product sum", product.sum().item(), "nonzero", int((product != 0).sum()), "arriving nonzero", int((arriving != 0).sum()))

# 13.3 The gradient of the loss with respect to the pixels.
image = x.clone().requires_grad_()
F.cross_entropy(model(image), y).backward()
g = image.grad[0, 0]
fig, ax = plt.subplots(1, 2, figsize=(4.3, 2.45))
ax[0].imshow(x[0, 0], vmin=0, vmax=1)
ax[0].set_title("image 406, labeled 5", color=MUTED)
lim = 1.3
im = ax[1].imshow(g, cmap="RdBu_r", vmin=-lim, vmax=lim)
ax[1].set_title("gradient of its loss, per pixel", color=MUTED)
for a_ in ax:
    bare(a_)
fig.subplots_adjust(left=0.01, right=0.99, top=0.9, bottom=0.15, wspace=0.07)
pos = ax[1].get_position()
cax = fig.add_axes([pos.x0 + 0.04, 0.07, pos.width - 0.08, 0.022])
cb = fig.colorbar(im, cax=cax, orientation="horizontal", ticks=[-lim, 0, lim])
cb.outline.set_visible(False)
cb.ax.tick_params(length=0, pad=2)
save(fig, "ch13-pixels.png")
print("pixel grad", g.max().item(), g.min().item(), int((g != 0).sum()), divmod(g.argmax().item(), 28), divmod(g.argmin().item(), 28))
