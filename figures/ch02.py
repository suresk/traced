"""Figures for Chapter 2."""
import matplotlib.pyplot as plt
import numpy as np
import torch
from matplotlib.patches import Rectangle
from PIL import Image

from style import ACCENT, MUTED, WIDTH, bare, grid, row, save, save_html

image = Image.open("images/strawberries.jpg")
small = image.resize((56, 56), Image.BOX)
s = np.array(small)
t = torch.from_numpy(s).permute(2, 0, 1).float() / 255
PATCH = (15, 21, 30, 36)  # rows 15-20, columns 30-35
POINTS = {"fruit": (30, 25), "leaf": (16, 32), "highlight": (41, 8), "shadow": (51, 26)}


def outline(ax, color="white"):
    r0, r1, c0, c1 = PATCH
    ax.add_patch(Rectangle((c0 - 0.5, r0 - 0.5), c1 - c0, r1 - r0, fill=False, ec=color, lw=1.1))


# 2.1 The photograph, and the 56 x 56 version with its pixels visible.
fig, ax = plt.subplots(1, 2, figsize=(5.6, 2.98))
ax[0].imshow(image)
ax[0].set_xlabel("448 × 448 pixels", color=MUTED, labelpad=5)
ax[1].imshow(s)
for k in range(57):
    ax[1].axhline(k - 0.5, color="#00000030", lw=0.2)
    ax[1].axvline(k - 0.5, color="#00000030", lw=0.2)
outline(ax[1])
for (r, c) in POINTS.values():
    ax[1].add_patch(Rectangle((c - 0.5, r - 0.5), 1, 1, fill=False, ec="white", lw=0.9))
ax[1].set_xlabel("56 × 56 pixels, each the mean of an 8 × 8 block", color=MUTED, labelpad=5)
for a_ in ax:
    bare(a_)
fig.subplots_adjust(left=0.005, right=0.995, top=0.995, bottom=0.085, wspace=0.05)
save(fig, "ch02-photo.png")

# 2.2 Four pixels as swatches.
rows = []
for name, (r, c) in POINTS.items():
    v = s[r, c]
    rows.append(f'<tr><td class="sw" style="background:rgb({v[0]},{v[1]},{v[2]})"></td><td class="swn">{name}</td>'
                f'<td class="swc">s[{r}, {c}]</td><td class="swv" style="color:#c0261c">{v[0]}</td>'
                f'<td class="swv" style="color:#2d7d2a">{v[1]}</td><td class="swv" style="color:#2c50c4">{v[2]}</td></tr>')
save_html('<table class="swatches"><tr><th></th><th></th><th></th><th>red</th><th>green</th><th>blue</th></tr>' + "".join(rows) + "</table>", "ch02-swatches.html")

# 2.3 The three planes as gray images.
fig, ax = plt.subplots(1, 4, figsize=(WIDTH, 1.72))
ax[0].imshow(s)
ax[0].set_xlabel("all three", color=MUTED, labelpad=4)
for k, (name, color) in enumerate([("red  t[0]", "#c0261c"), ("green  t[1]", "#2d7d2a"), ("blue  t[2]", "#2c50c4")]):
    ax[k + 1].imshow(t[k], vmin=0, vmax=1)
    ax[k + 1].set_xlabel(name, color=color, labelpad=4)
for a_ in ax:
    outline(a_)
    bare(a_)
fig.subplots_adjust(left=0.005, right=0.995, top=0.99, bottom=0.13, wspace=0.05)
save(fig, "ch02-planes.png")

# 2.4 The patch as three grids of numbers, each tinted with its own color.
r0, r1, c0, c1 = PATCH


def tint(k):
    def color(v):
        rgb = [0, 0, 0]
        rgb[k] = v
        if k == 2:  # pure blue is too dark to read numbers on; lift it
            rgb = [round(v * 0.25), round(v * 0.4), v]
        return f"rgb({rgb[0]},{rgb[1]},{rgb[2]})", ("#111111" if v >= 200 and k == 1 else "#f2f2f2")  # dark text only on bright green
    return color


grids = [grid(s[r0:r1, c0:c1, k], color=tint(k), cls="mid", rows=range(r0, r1), cols=range(c0, c1), label=n)
         for k, n in enumerate(["red", "green", "blue"])]
save_html(row(*grids), "ch02-patch.html")

# 2.5 Gray from color.
w = torch.tensor([0.299, 0.587, 0.114])
gray = (w.view(3, 1, 1) * t).sum(dim=0)
fig, ax = plt.subplots(1, 2, figsize=(3.9, 2.12))
ax[0].imshow(s)
ax[0].set_xlabel("t, three channels", color=MUTED, labelpad=4)
ax[1].imshow(gray, vmin=0, vmax=1)
ax[1].set_xlabel("gray, their weighted sum", color=MUTED, labelpad=4)
for a_ in ax:
    bare(a_)
fig.subplots_adjust(left=0.005, right=0.995, top=0.99, bottom=0.11, wspace=0.05)
save(fig, "ch02-gray.png")

# A2.1 Channels swapped, and red removed.
swapped = t[[2, 1, 0]]
no_red = t.clone()
no_red[0] = 0
fig, ax = plt.subplots(1, 3, figsize=(4.8, 1.78))
for a_, img, name in zip(ax, [t, swapped, no_red], ["t", "t[[2, 1, 0]]", "red plane set to 0"]):
    a_.imshow(img.permute(1, 2, 0).numpy())
    a_.set_xlabel(name, color=MUTED, labelpad=4)
    bare(a_)
fig.subplots_adjust(left=0.005, right=0.995, top=0.99, bottom=0.13, wspace=0.05)
save(fig, "ch02-swapped.png")
