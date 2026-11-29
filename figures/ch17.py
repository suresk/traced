"""Figures for Chapter 17."""
import sys

import matplotlib.pyplot as plt
import torch
from matplotlib.patches import Rectangle

sys.path.insert(0, "chapters")
from gpt import GPT  # noqa: E402
from words import ID, NAMES, PLACES, THINGS, VOCAB, encode  # noqa: E402
from style import ACCENT, MUTED, TEAL, VIOLET, WIDTH, save  # noqa: E402

model = GPT(55, 16, 2, 2, 16)
model.load_state_dict(torch.load("weights/lm.pt"))
E, P = model.tok.weight.detach(), model.pos.weight.detach()
ids = encode("When Mary and John went to the store, John gave a drink to")
toks = [VOCAB[i] for i in ids]
other = [w for w in VOCAB if w not in NAMES + PLACES + THINGS]
order = [ID[w] for w in NAMES + PLACES + THINGS + other]
bounds = [0, 16, 24, 32, 55]
names = ["names", "places", "things", "other"]
LIM = 2.5

# 17.1 The embedding table, one column per token, grouped by kind.
fig, ax = plt.subplots(figsize=(WIDTH, 2.25))
im = ax.imshow(E[order].T, cmap="RdBu_r", vmin=-LIM, vmax=LIM, aspect="auto")
ax.set_xticks(range(55), [VOCAB[i] for i in order], rotation=90, fontsize=5)
ax.set_yticks([0, 5, 10, 15])
ax.tick_params(length=0, pad=1.5)
for b in bounds[1:-1]:
    ax.axvline(b - 0.5, color="#1d2329", lw=0.6)
for b0, b1, n in zip(bounds[:-1], bounds[1:], names):
    ax.text((b0 + b1 - 1) / 2, -1.0, n, ha="center", va="bottom", fontsize=6.4, color=MUTED)
ax.add_patch(Rectangle((-0.5, -0.5), 1, 16, fill=False, ec="#111111", lw=0.9, clip_on=False))
ax.set_ylabel("the 16 numbers")
for sp in ax.spines.values():
    sp.set_visible(False)
fig.tight_layout(pad=0.4)
save(fig, "ch17-table.png")

# Not placed in the chapter since the second pass (it was Figure 17.3; see review/cuts/ch17.md).
# Cosine similarity between every pair of rows, in the same grouping.
unit = E / E.norm(dim=1, keepdim=True)
C = (unit @ unit.T)[order][:, order]
fig, ax = plt.subplots(figsize=(3.5, 3.5))
ax.imshow(C, cmap="RdBu_r", vmin=-1, vmax=1)
for b in bounds[1:-1]:
    ax.axvline(b - 0.5, color="#1d2329", lw=0.5)
    ax.axhline(b - 0.5, color="#1d2329", lw=0.5)
mid = [(b0 + b1 - 1) / 2 for b0, b1 in zip(bounds[:-1], bounds[1:])]
ax.set_xticks(mid, names, fontsize=6.4)
ax.set_yticks(mid, names, fontsize=6.4, rotation=90, va="center")
ax.tick_params(length=0)
for sp in ax.spines.values():
    sp.set_visible(False)
fig.tight_layout(pad=0.4)
save(fig, "ch17-similar.png")

# 17.2 The words as points, before and after training. Sixteen dimensions cannot be drawn, so
# each panel is the view onto the flat sheet through the centers of the three groups.
torch.manual_seed(0)
E0 = GPT(55, 16, 2, 2, 16).tok.weight.detach()  # the table training started from
kinds = ((NAMES, ACCENT, "names"), (PLACES, TEAL, "places"), (THINGS, VIOLET, "things"))
fig, ax = plt.subplots(1, 2, figsize=(WIDTH, 3.25))
panels = []  # (axes, word, x, y, color): labeled below, once the layout is final
for a_, table, title in ((ax[0], E0, "before training"), (ax[1], E, "after training")):
    centers = torch.stack([table[[ID[w] for w in words]].mean(dim=0) for words, _, _ in kinds])
    d1 = centers[1] - centers[0]
    d1 = d1 / d1.norm()
    d2 = centers[2] - centers[0]
    d2 = d2 - (d2 @ d1) * d1
    d2 = d2 / d2.norm()
    flat = torch.stack([(table - centers.mean(dim=0)) @ d1, (table - centers.mean(dim=0)) @ d2], dim=1)
    for words, color, _ in kinds:
        for w in words:
            px, py = flat[ID[w]].tolist()
            a_.plot(px, py, "o", ms=2.6, color=color)
            panels.append((a_, w, px, py, color))
    a_.text(0.03, 0.97, title, transform=a_.transAxes, va="top", fontsize=8, color=MUTED)
    a_.set_xlim(-3.4, 3.8)
    a_.set_ylim(-3.6, 3.6)
    a_.set_aspect("equal")
    a_.set_xticks([])
    a_.set_yticks([])
    for sp in a_.spines.values():
        sp.set_visible(True)
        sp.set_color("#c4cad0")
for n, (_, color, name) in enumerate(kinds):
    fig.text(0.38 + 0.12 * n, 0.035, name, color=color, fontsize=7, ha="center")
fig.tight_layout(pad=0.4, w_pad=1.2, rect=(0, 0.07, 1, 1))


def place_labels(a_, points, size=5.2):
    """Label each point where the label touches no other label and no dot.

    The spots tried are beside, above and below the point, then farther out with a thin line
    back to it. Points in the tightest clusters choose first.
    """
    fig.canvas.draw()
    rend = fig.canvas.get_renderer()
    pt = fig.dpi / 72
    dots = [a_.transData.transform((x, y)) for _, x, y, _ in points]
    inside = a_.get_window_extent(rend)
    r = 1.9 * pt  # a dot's radius, with a little air
    taken = []  # boxes of the labels placed so far: (x0, y0, x1, y1) in pixels

    def cost(box, me):
        x0, y0, x1, y1 = box
        air = 1.6 * pt  # two labels side by side need a gap, or they read as one word
        c = sum(max(0, min(x1, b[2]) - max(x0, b[0]) + air) * max(0, min(y1, b[3]) - max(y0, b[1])) for b in taken)
        for n, (dx, dy) in enumerate(dots):
            if n != me and x0 - r < dx < x1 + r and y0 - r < dy < y1 + r:
                c += (x1 - x0) * (y1 - y0)
        if x0 < inside.x0 + 2 or x1 > inside.x1 - 2 or y0 < inside.y0 + 2 or y1 > inside.y1 - 2:
            c += 1e9
        return c

    def crowd(n):
        return -sum(1 for d in dots if abs(d[0] - dots[n][0]) < 22 * pt and abs(d[1] - dots[n][1]) < 9 * pt)

    for n in sorted(range(len(points)), key=crowd):
        w, x, y, color = points[n]
        t = a_.text(x, y, w, fontsize=size, color=color)
        e = t.get_window_extent(rend)
        tw, th = e.width, e.height
        t.remove()
        best = None
        for far in (0, 5, 9, 13, 18):  # points of extra distance from the dot
            for ux, uy in ((1, 0), (-1, 0), (0, 1), (0, -1), (1, 1), (1, -1), (-1, 1), (-1, -1)):
                gap = (3.0 + far) * pt
                cx = dots[n][0] + ux * (gap + tw / 2) if ux else dots[n][0]
                cy = dots[n][1] + uy * (gap + th / 2) if uy else dots[n][1]
                if ux and uy:  # a diagonal sits closer than the two offsets would put it
                    cx, cy = dots[n][0] + ux * (gap * 0.6 + tw / 2), dots[n][1] + uy * (gap * 0.6 + th / 2)
                box = (cx - tw / 2, cy - th / 2, cx + tw / 2, cy + th / 2)
                c = cost(box, n) + far * 0.01
                if best is None or c < best[0]:
                    best = (c, box, far, cx, cy)
            if best[0] < 1:
                break
        _, box, far, cx, cy = best
        taken.append(box)
        tx, ty = a_.transData.inverted().transform((cx, cy))
        a_.text(tx, ty, w, fontsize=size, color=color, ha="center", va="center")
        if far:
            ex = min(max(dots[n][0], box[0]), box[2])  # the nearest point of the label's box
            ey = min(max(dots[n][1], box[1]), box[3])
            lx, ly = a_.transData.inverted().transform((ex, ey))
            a_.plot([x, lx], [y, ly], lw=0.35, color=color, alpha=0.7, zorder=1)


for a_ in ax:
    place_labels(a_, [(w, x, y, c) for b_, w, x, y, c in panels if b_ is a_])
save(fig, "ch17-points.png")

# 17.3 Token vectors, position vectors and their sum for the sentence.
fig, ax = plt.subplots(1, 3, figsize=(WIDTH, 2.3), sharey=True)
for a_, m, name in ((ax[0], E[ids], "token vectors  E[ids]"), (ax[1], P[:14], "position vectors  P[:14]"), (ax[2], E[ids] + P[:14], "their sum  x")):
    a_.imshow(m, cmap="RdBu_r", vmin=-LIM, vmax=LIM, aspect="auto")
    a_.set_title(name, color=MUTED)
    a_.set_xticks([0, 5, 10, 15])
    a_.tick_params(length=0)
    for sp in a_.spines.values():
        sp.set_visible(False)
ax[0].set_yticks(range(14), [f"{t}  {n}" for n, t in enumerate(toks)], fontsize=6)
for r in (3, 9):
    for a_ in ax:
        a_.add_patch(Rectangle((-0.5, r - 0.5), 16, 1, fill=False, ec="#111111", lw=0.7))
fig.tight_layout(pad=0.4, w_pad=1.0)
save(fig, "ch17-sum.png")
