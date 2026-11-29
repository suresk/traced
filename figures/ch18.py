"""Figures for Chapter 18."""
import math
import sys

import matplotlib.pyplot as plt
import torch
from matplotlib.patches import FancyBboxPatch, Rectangle

sys.path.insert(0, "chapters")
from gpt import GPT  # noqa: E402
from words import ID, NAMES, PLACES, THINGS, VOCAB, encode  # noqa: E402
from style import ACCENT, MUTED, TEAL, VIOLET, GOLD, WIDTH, save  # noqa: E402

model = GPT(55, 16, 2, 2, 16)
model.load_state_dict(torch.load("weights/lm.pt"))
model.eval()
ids = torch.tensor(encode("When Mary and John went to the store, John gave a drink to"))
toks = [VOCAB[i] for i in ids]
block = model.blocks[0]
with torch.no_grad():
    x = model.tok(ids) + model.pos(torch.arange(14))
    u = block.ln1(x)
W, bias = block.attn.qkv.weight.detach(), block.attn.qkv.bias.detach()
q = W[0:8] @ u[13] + bias[0:8]
K = u @ W[16:24].T + bias[16:24]
V = u @ W[32:40].T + bias[32:40]
scores = K @ q / math.sqrt(8)
a = torch.softmax(scores, dim=0)
out = a @ V

# 18.1 The three-token example: keys, scores, weights, values and the blend.
tk = torch.tensor([[2.0, 0.0], [0.0, 1.0], [-1.0, 1.0]])
tv = torch.tensor([[10.0, 0.0], [0.0, 10.0], [5.0, 5.0]])
tq = torch.tensor([1.0, 1.0])
ts = tk @ tq
tw = torch.softmax(ts, dim=0)
fig = plt.figure(figsize=(5.6, 2.2))
ax = fig.add_axes([0, 0, 1, 1])
ax.set_xlim(0, 5.6)
ax.set_ylim(0, 2.2)
ax.axis("off")


def cell(x0, y0, w, text, color, h=0.3, weight="normal"):
    ax.add_patch(FancyBboxPatch((x0, y0), w, h, boxstyle="round,pad=0.01,rounding_size=0.03", fc="white", ec=color, lw=0.9))
    ax.text(x0 + w / 2, y0 + h / 2, text, ha="center", va="center", fontsize=6.6, family="monospace", color="#1d2329", weight=weight)


def pair(v, fmt="{:g}"):
    return "[" + ", ".join(fmt.format(c) for c in v.tolist()) + "]"


for x0, head in ((0.1, "token"), (0.62, "key"), (1.55, "score"), (2.3, "weight"), (3.55, "value"), (4.55, "weight × value")):
    ax.text(x0, 1.62, head, fontsize=6.4, color=MUTED, ha="left", va="bottom")
ax.text(1.55, 1.98, "query", fontsize=6.4, color=MUTED, ha="right", va="center")
cell(1.62, 1.83, 0.6, pair(tq), ACCENT)
ax.text(1.4, 1.5, "key · query", fontsize=5.4, color=MUTED, ha="left", va="bottom")
for n in range(3):
    y0 = 1.1 - 0.42 * n
    ax.text(0.1, y0 + 0.15, str(n), fontsize=7, va="center")
    cell(0.62, y0, 0.62, pair(tk[n]), TEAL)
    ax.text(1.72, y0 + 0.15, f"{ts[n].item():g}", fontsize=7, va="center", ha="center")
    ax.add_patch(Rectangle((2.3, y0 + 0.06), 1.0 * tw[n].item(), 0.18, color=ACCENT if n == 0 else "#9aa5ad"))
    ax.text(2.3 + 1.0 * tw[n].item() + 0.05, y0 + 0.15, f"{tw[n].item():.3f}", fontsize=6.4, va="center", family="monospace")
    cell(3.55, y0, 0.7, pair(tv[n]), VIOLET)
    ax.text(4.55, y0 + 0.15, pair(tw[n] * tv[n], "{:.2f}"), fontsize=6.6, va="center", family="monospace")
ax.plot([4.5, 5.5], [0.2, 0.2], color=MUTED, lw=0.5)
ax.text(4.45, 0.05, "sum", fontsize=6.4, color=MUTED, ha="right", va="center")
ax.text(4.55, 0.05, pair(tw @ tv, "{:.2f}"), fontsize=6.6, va="center", family="monospace", color=ACCENT, weight="bold")
ax.text(1.92, 0.98, "softmax", fontsize=5.4, color=MUTED, rotation=0, ha="left", va="center")
save(fig, "ch18-toy.png")

# 18.2 The computation as a diagram.
Wd, Hd = WIDTH, 2.35
fig = plt.figure(figsize=(Wd, Hd))
ax = fig.add_axes([0, 0, 1, 1])
ax.set_xlim(0, Wd)
ax.set_ylim(0, Hd)
ax.axis("off")


def box(x0, y0, w, h, text, color="#9aa5ad", sub=None, fc="white"):
    ax.add_patch(FancyBboxPatch((x0, y0), w, h, boxstyle="round,pad=0.01,rounding_size=0.04", fc=fc, ec=color, lw=0.9))
    ax.text(x0 + w / 2, y0 + h / 2 + (0.06 if sub else 0), text, ha="center", va="center", fontsize=7, color="#1d2329")
    if sub:
        ax.text(x0 + w / 2, y0 + h / 2 - 0.09, sub, ha="center", va="center", fontsize=5.6, color=MUTED, family="monospace")


def arrow(x1, y1, x2, y2, color="#1d2329"):
    ax.annotate("", xy=(x2, y2), xytext=(x1, y1), arrowprops=dict(arrowstyle="-|>", color=color, lw=0.7, mutation_scale=6))


box(0.1, 1.72, 1.25, 0.42, "vector at position 13", ACCENT, "u[13], 16 numbers")
box(0.1, 0.72, 1.25, 0.42, "all 14 vectors", "#9aa5ad", "u, [14, 16]")
box(1.85, 1.72, 0.85, 0.42, "query", ACCENT, "8 numbers")
box(1.85, 0.98, 0.85, 0.42, "keys", TEAL, "[14, 8]")
box(1.85, 0.24, 0.85, 0.42, "values", VIOLET, "[14, 8]")
box(3.2, 1.35, 0.95, 0.42, "14 scores", "#9aa5ad", "query · key / √8")
box(4.55, 1.35, 0.85, 0.42, "14 weights", "#9aa5ad", "softmax")
box(4.55, 0.24, 1.45, 0.42, "weighted sum of values", ACCENT, "8 numbers")
arrow(1.37, 1.93, 1.83, 1.93)
arrow(1.37, 1.0, 1.83, 1.17)
arrow(1.37, 0.84, 1.83, 0.5)
arrow(2.72, 1.9, 3.18, 1.66)
arrow(2.72, 1.2, 3.18, 1.46)
arrow(4.17, 1.56, 4.53, 1.56)
arrow(4.97, 1.33, 5.1, 0.68)
arrow(2.72, 0.45, 4.53, 0.45)
for (x0, y0, t) in ((1.6, 2.03, "Wq"), (1.52, 1.2, "Wk"), (1.72, 0.74, "Wv")):
    ax.text(x0, y0, t, fontsize=6, color=MUTED, ha="center", family="monospace")
save(fig, "ch18-diagram.png")

# 18.3 The 14 scores and the 14 weights.
fig, ax = plt.subplots(1, 2, figsize=(WIDTH, 2.0))
labels = [f"{t}" for t in toks]
colors = [ACCENT if t == 9 else "#9aa5ad" for t in range(14)]
ax[0].bar(range(14), scores, color=colors, width=0.72)
ax[0].axhline(0, color=MUTED, lw=0.5)
ax[0].set_title("scores", color=MUTED)
ax[1].bar(range(14), a, color=colors, width=0.72)
ax[1].set_title("weights, after softmax", color=MUTED)
ax[1].set_ylim(0, 1.08)
ax[1].text(9, a[9].item() + 0.02, f"{a[9].item():.4f}", ha="center", va="bottom", fontsize=6.3, color=ACCENT)
ax[0].text(9, scores[9].item() + 0.15, f"{scores[9].item():.2f}", ha="center", va="bottom", fontsize=6.3, color=ACCENT)
for a_ in ax:
    a_.set_xticks(range(14), labels, rotation=60, ha="right", fontsize=6)
    a_.tick_params(axis="x", length=0, pad=1)
    a_.spines["bottom"].set_visible(False)
fig.tight_layout(pad=0.4, w_pad=1.4)
save(fig, "ch18-scores.png")

# Not placed in the chapter since the second pass (it was Figure 18.4; see review/cuts/ch18.md).
# The values, their weights and the result.
fig = plt.figure(figsize=(4.7, 3.05))
a_w = fig.add_axes([0.17, 0.27, 0.13, 0.66])
a_v = fig.add_axes([0.36, 0.27, 0.6, 0.66])
a_o = fig.add_axes([0.36, 0.1, 0.6, 0.66 / 14])
a_w.barh(range(14), a, color=colors, height=0.75)
a_w.set_ylim(13.5, -0.5)
a_w.set_xlim(1.05, 0)
a_w.set_yticks(range(14), toks, fontsize=6)
a_w.set_xticks([1, 0])
a_w.tick_params(axis="y", length=0)
a_w.set_title("weights", color=MUTED)
a_w.spines["left"].set_visible(False)
LIM = 2.6
a_v.imshow(V, cmap="RdBu_r", vmin=-LIM, vmax=LIM, aspect="auto")
a_v.add_patch(Rectangle((-0.5, 8.5), 8, 1, fill=False, ec="#111111", lw=0.9))
a_v.set_title("values  V", color=MUTED)
a_o.imshow(out.view(1, 8), cmap="RdBu_r", vmin=-LIM, vmax=LIM, aspect="auto")
for a_ in (a_v, a_o):
    a_.set_xticks([])
    a_.set_yticks([])
    for sp in a_.spines.values():
        sp.set_visible(False)
fig.text(0.33, 0.1 + 0.33 / 14, "the weighted sum", ha="right", va="center", fontsize=6.6, color=MUTED)
save(fig, "ch18-values.png")

# 18.4 The score the final "to" would give to every token at every position.
with torch.no_grad():
    every = block.ln1(model.tok.weight[None] + model.pos.weight[:14, None])
table = (every @ W[16:24].T + bias[16:24]) @ q / math.sqrt(8)
other = [w for w in VOCAB if w not in NAMES + PLACES + THINGS]
order = [ID[w] for w in NAMES + PLACES + THINGS + other]
bounds = [0, 16, 24, 32, 55]
fig, ax = plt.subplots(figsize=(WIDTH, 2.45))
im = ax.imshow(table[:, order], cmap="RdBu_r", vmin=-7.2, vmax=7.2, aspect="auto")
ax.set_xticks(range(55), [VOCAB[i] for i in order], rotation=90, fontsize=5)
ax.set_yticks(range(14), [f"{t}  {n}" for n, t in enumerate(toks)], fontsize=5.6)
ax.tick_params(length=0, pad=1.5)
for b in bounds[1:-1]:
    ax.axvline(b - 0.5, color="#1d2329", lw=0.6)
for b0, b1, n in zip(bounds[:-1], bounds[1:], ["names", "places", "things", "other"]):
    ax.text((b0 + b1 - 1) / 2, -0.75, n, ha="center", va="bottom", fontsize=6.4, color=MUTED)
for t in range(14):
    ax.add_patch(Rectangle((order.index(ids[t].item()) - 0.5, t - 0.5), 1, 1, fill=False, ec="#111111", lw=0.8))
for sp in ax.spines.values():
    sp.set_visible(False)
cb = fig.colorbar(im, ax=ax, fraction=0.025, pad=0.015, ticks=[-7, 0, 7])
cb.outline.set_visible(False)
cb.ax.tick_params(length=0, labelsize=5.6)
fig.tight_layout(pad=0.4)
save(fig, "ch18-where.png")
