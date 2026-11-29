"""Figures for Chapter 10."""
import sys

import matplotlib.pyplot as plt
import torch
import torch.nn.functional as F
from matplotlib.patches import Rectangle
from torch import nn
from torchvision import datasets

sys.path.insert(0, "chapters")
from cnn import Net  # noqa: E402
from style import ACCENT, MUTED, TEAL, WIDTH, bare, save  # noqa: E402

test = datasets.MNIST("data", train=False, download=True)
model = Net()
model.load_state_dict(torch.load("weights/cnn.pt"))
model.eval()
linear = nn.Linear(784, 10)
linear.load_state_dict(torch.load("weights/linear.pt"))
f = test.data[0].float() / 255
x = f.view(1, 1, 28, 28)
with torch.no_grad():
    r1 = F.relu(model.conv1(x))
    h1 = F.max_pool2d(r1, 2)
    r2 = F.relu(model.conv2(h1))
    h2 = F.max_pool2d(r2, 2)
    v = h2.flatten(start_dim=1)
    out = model.fc(v)
    probs = torch.softmax(out, dim=1)[0]

# 10.1 Every tensor between the digit and the answer.
Wd, Hd = WIDTH, 6.05
fig = plt.figure(figsize=(Wd, Hd))
L = 1.42  # left edge of the pictures, in inches


def axes(l, b, w, h):
    return fig.add_axes([l / Wd, b / Hd, w / Wd, h / Hd])


def label(y, name, shape, count):
    fig.text(0.04 / Wd, y / Hd, name, fontsize=7.4, color="#1d2329", va="center", fontweight="bold")
    fig.text(0.04 / Wd, (y - 0.15) / Hd, shape, fontsize=6.6, color=MUTED, va="center", family="monospace")
    fig.text(0.04 / Wd, (y - 0.29) / Hd, count, fontsize=6.4, color=MUTED, va="center")


def mark(ax, r, c):
    ax.add_patch(Rectangle((c - 0.5, r - 0.5), 1, 1, fill=False, ec=ACCENT, lw=0.9))


y = Hd - 1.02
a_ = axes(L, y, 0.95, 0.95)
a_.imshow(f, vmin=0, vmax=1)
a_.add_patch(Rectangle((6.5, 7.5), 3, 3, fill=False, ec=ACCENT, lw=0.9))
bare(a_)
label(y + 0.62, "the digit", "[1, 1, 28, 28]", "784 values")

rows = [
    (r1[0], 8, 0.565, "conv 1, ReLU", "[1, 8, 26, 26]", "5,408 values", 3.2, (2, 8, 7)),
    (h1[0], 8, 0.565, "pool", "[1, 8, 13, 13]", "1,352 values", 3.2, (2, 4, 3)),
    (r2[0], 16, 0.273, "conv 2, ReLU", "[1, 16, 11, 11]", "1,936 values", 6.0, (2, 3, 3)),
    (h2[0], 16, 0.273, "pool", "[1, 16, 5, 5]", "400 values", 6.0, (2, 1, 1)),
]
for maps, n, size, name, shape, count, vmax, (mc, mr, mcol) in rows:
    y -= size + (0.3 if n == 8 else 0.42)
    for c in range(n):
        a_ = axes(L + c * (size + 0.018), y, size, size)
        a_.imshow(maps[c], vmin=0, vmax=vmax)
        bare(a_)
        if c == mc:
            mark(a_, mr, mcol)
    label(y + size / 2 + 0.14, name, shape, count)

y -= 0.5
a_ = axes(L, y, 4.64, 0.13)
a_.imshow(v, vmin=0, vmax=6.0, aspect="auto")
a_.add_patch(Rectangle((55.5, -0.5), 1, 1, fill=False, ec=ACCENT, lw=0.9, clip_on=False))
bare(a_)
label(y + 0.2, "flatten", "[1, 400]", "400 values")

y -= 1.22
a_ = axes(L + 0.25, y + 0.2, 1.95, 0.8)
colors = [ACCENT if d == 7 else "#9aa5ad" for d in range(10)]
a_.bar(range(10), out[0], color=colors, width=0.7)
a_.axhline(0, color=MUTED, lw=0.4)
a_.set_xticks(range(10))
a_.tick_params(axis="x", length=0)
a_.set_yticks([-15, 0, 15])
a_.spines["bottom"].set_visible(False)
a_.set_title("logits", color=MUTED, pad=2)
a_ = axes(L + 2.65, y + 0.2, 1.95, 0.8)
a_.bar(range(10), probs, color=colors, width=0.7)
a_.set_xticks(range(10))
a_.tick_params(axis="x", length=0)
a_.set_yticks([0, 1])
a_.set_title("probabilities", color=MUTED, pad=2)
label(y + 0.72, "linear, softmax", "[1, 10]", "10 values")
save(fig, "ch10-forward.png")

# 10.2 What each of the 16 channels adds to the logit for 7.
w7 = model.fc.weight[7].detach()
by_channel = (w7 * v[0]).view(16, 5, 5).sum(dim=(1, 2))
fig, ax = plt.subplots(figsize=(4.4, 1.7))
ax.bar(range(16), by_channel, color=[ACCENT if c == 2 else TEAL if v_ > 0 else "#9aa5ad" for c, v_ in enumerate(by_channel.tolist())], width=0.7)
ax.axhline(0, color=MUTED, lw=0.5)
ax.set_xticks(range(16))
ax.tick_params(axis="x", length=0)
ax.spines["bottom"].set_visible(False)
ax.set_xlabel("channel of the last feature maps")
ax.set_ylabel("added to the logit for 7")
fig.tight_layout(pad=0.4)
save(fig, "ch10-channels.png")

# 10.3 The probability of 7 as the digit is moved, for both classifiers. The ink runs from
# column 6 to column 21, so six columns either way cuts nothing off.
def shifted(images, dx):
    padded = F.pad(images, (8, 8, 0, 0))
    return padded[:, :, :, 8 - dx:36 - dx]


def features(images):
    a = F.max_pool2d(F.relu(model.conv1(images)), 2)
    return F.max_pool2d(F.relu(model.conv2(a)), 2)


shifts = list(range(-6, 7))
pc, pl = [], []
with torch.no_grad():
    for s in shifts:
        m = shifted(x, s)
        pc.append(torch.softmax(model(m), dim=1)[0, 7].item())
        pl.append(torch.softmax(linear(m.flatten(start_dim=1)), dim=1)[0, 7].item())
fig, ax = plt.subplots(figsize=(4.2, 1.9))
ax.plot(shifts, pc, "-o", color=ACCENT, ms=3, lw=1.2, label="convolutional network")
ax.plot(shifts, pl, "-o", color=TEAL, ms=3, lw=1.2, label="linear classifier")
ax.axvline(0, color=MUTED, lw=0.4, ls=":")
ax.set_xticks(range(-6, 7, 2))
ax.set_xlabel("columns the digit is moved (left is negative, right is positive)")
ax.set_ylabel("probability of 7")
ax.set_yticks([0, 0.5, 1])
ax.legend(frameon=True, facecolor="white", edgecolor="none", framealpha=1, loc="lower center", bbox_to_anchor=(0.5, 0.02))
fig.tight_layout(pad=0.4)
save(fig, "ch10-shift.png")
print([round(v_, 3) for v_ in pc], [round(v_, 3) for v_ in pl])

# 10.4 Where the bar detector (second-layer channel 2) responds: on average for the test
# set's 7s and 5s, and for our 7 before and after it is moved six columns right.
Xt = (test.data.float() / 255).unsqueeze(1)
with torch.no_grad():
    bars = features(Xt)[:, 2]
    panels = [
        (bars[test.targets == 7].mean(dim=0), "average of the 7s"),
        (bars[test.targets == 5].mean(dim=0), "average of the 5s"),
        (features(x)[0, 2], "our 7"),
        (features(shifted(x, 6))[0, 2], "our 7, six columns right"),
    ]
fig, ax = plt.subplots(1, 4, figsize=(5.6, 1.62))
for a_, (m, name) in zip(ax, panels):
    a_.imshow(m, vmin=0, vmax=8)
    for i in range(5):
        for j in range(5):
            val = m[i, j].item()
            a_.text(j, i, f"{val:.1f}", ha="center", va="center", fontsize=5.2,
                    color="#111111" if val > 4.4 else "#d9dee2")
    a_.add_patch(Rectangle((2.5, 0.5), 2, 1, fill=False, ec=ACCENT, lw=1.0))
    a_.set_xlabel(name, color=MUTED, labelpad=4)
    bare(a_)
fig.subplots_adjust(left=0.005, right=0.995, top=0.99, bottom=0.14, wspace=0.07)
save(fig, "ch10-bar.png")
