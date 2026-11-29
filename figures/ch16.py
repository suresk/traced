"""Figures for Chapter 16."""
import sys

import matplotlib.pyplot as plt
import tiktoken
import torch
import torch.nn.functional as F

sys.path.insert(0, "chapters")
from words import VOCAB, encode  # noqa: E402
from style import ACCENT, MUTED, WIDTH, chips, save, save_html  # noqa: E402

text = "When Mary and John went to the store, John gave a drink to"
ids = encode(text)
toks = [VOCAB[i] for i in ids]
enc = tiktoken.get_encoding("gpt2")

# 16.1 The sentence as 14 tokens with their ids.
save_html(chips(toks, ids), "ch16-tokens.html")

# 16.2 The same sentence one-hot: 14 rows of 55, a single 1 in each.
onehot = F.one_hot(torch.tensor(ids), num_classes=55)
fig, ax = plt.subplots(figsize=(WIDTH, 2.05))
ax.imshow(onehot, cmap="Greys", vmin=0, vmax=1, aspect="auto")
ax.set_yticks(range(14), toks, fontsize=6)
ax.set_xticks([0, 8, 12, 20, 23, 31, 48, 50, 54], ["0\n,", "8\nJohn", "12\nMary", "20\nWhen", "23\nand", "31\ndrink", "48\nstore", "50\nto", "54"], fontsize=5.8)
ax.tick_params(length=0)
for k in range(15):
    ax.axhline(k - 0.5, color="#e4e7ea", lw=0.3)
for sp in ax.spines.values():
    sp.set_visible(True)
    sp.set_color("#c4cad0")
ax.set_xlabel("position in the vocabulary")
fig.tight_layout(pad=0.4)
save(fig, "ch16-onehot.png")

# 16.3 GPT-2's tokens for the sentence, and for a few single words.
big = enc.encode(text)
parts = ['<p class="chips-label">the sentence, 14 tokens</p>', chips([enc.decode([i]) for i in big], big)]
row = []
for s in (" Mary", "Mary", " mary", " strawberries", "strawberries", " tokenization"):
    piece = enc.encode(s)
    row.append(chips([enc.decode([i]) for i in piece], piece))
parts.append('<p class="chips-label">six strings</p><div style="display:flex;flex-wrap:wrap;gap:4pt 16pt;justify-content:center">' + "".join(row) + "</div>")
save_html("".join(parts), "ch16-gpt2.html")

# 16.4 The whole model: every stage between the ids and the next word, with the shape of what
# passes from one to the next and the chapter that builds it.
from matplotlib.patches import FancyBboxPatch  # noqa: E402

from style import TEAL, VIOLET  # noqa: E402

Wd, Hd, LOW = WIDTH, 2.88, 0.34  # nothing is drawn below LOW, so the page does not get it
fig = plt.figure(figsize=(Wd, Hd - LOW))
ax = fig.add_axes([0, 0, 1, 1])
ax.set_xlim(0, Wd)
ax.set_ylim(LOW, Hd)
ax.axis("off")
GRAY, INK = "#9aa5ad", "#1d2329"


def box(x0, y0, w, h, title, sub=None, color=GRAY, chapter=None, size=7.6):
    ax.add_patch(FancyBboxPatch((x0, y0), w, h, boxstyle="round,pad=0.01,rounding_size=0.04", fc="white", ec=color, lw=0.9))
    ax.text(x0 + w / 2, y0 + h / 2 + (0.07 if sub else 0), title, ha="center", va="center", fontsize=size, color=INK)
    if sub:
        ax.text(x0 + w / 2, y0 + h / 2 - 0.09, sub, ha="center", va="center", fontsize=6.2, color=MUTED, family="monospace")
    if chapter:
        ax.text(x0 + w / 2, y0 + h + 0.06, chapter, ha="center", va="bottom", fontsize=6.4, color=MUTED)


def arrow(x1, y1, x2, y2, shape=None, dy=0.07):
    ax.annotate("", xy=(x2, y2), xytext=(x1, y1), arrowprops=dict(arrowstyle="-|>", color=INK, lw=0.7, mutation_scale=6))
    if shape:
        ax.text((x1 + x2) / 2, max(y1, y2) + dy, shape, ha="center", va="bottom", fontsize=6.2, color=ACCENT, family="monospace")


# Top row: ids, the two tables, the two blocks.
y, h = 1.74, 0.5  # the rows sit close: the figure shares a page with a listing
ax.text(0.1, y + 1.03, "the sentence, 14 tokens", ha="left", va="center", fontsize=6.4, color=MUTED)
ax.annotate("", xy=(0.5, y + h + 0.26), xytext=(0.5, y + 0.95), arrowprops=dict(arrowstyle="-|>", color=INK, lw=0.7, mutation_scale=6))
box(0.1, y, 0.8, h, "token ids", "14 integers", ACCENT, "Chapter 16")
box(1.4, y + 0.32, 1.0, 0.38, "token table", "[55, 16]", chapter="Chapter 17")
box(1.4, y - 0.2, 1.0, 0.38, "position table", "[16, 16]")
ax.text(1.9, y + 0.25, "+", ha="center", va="center", fontsize=9, color=ACCENT)
arrow(0.92, y + h / 2, 1.38, y + h / 2, "[14]")
for n, x0 in enumerate((2.9, 4.55)):
    ax.add_patch(FancyBboxPatch((x0, y - 0.2), 1.15, 0.9, boxstyle="round,pad=0.01,rounding_size=0.04", fc="#f6f7f8", ec=GRAY, lw=0.9))
    ax.text(x0 + 0.575, y + 0.76, f"block {n}" + (",  Chapters 18 to 20" if n == 0 else ",  the same again"), ha="center", va="bottom", fontsize=6.4, color=MUTED)
    box(x0 + 0.1, y + 0.28, 0.95, 0.34, "attention", color=TEAL, size=7.2)
    box(x0 + 0.1, y - 0.12, 0.95, 0.34, "MLP", color=VIOLET, size=7.2)
arrow(2.42, y + h / 2, 2.88, y + h / 2, "[14, 16]")
arrow(4.07, y + h / 2, 4.53, y + h / 2, "[14, 16]")

# The turn to the bottom row.
ax.plot([5.72, 5.9, 5.9, 0.6, 0.6], [y + h / 2, y + h / 2, 1.34, 1.34, 1.2], color=INK, lw=0.7)
ax.annotate("", xy=(0.6, 1.08), xytext=(0.6, 1.22), arrowprops=dict(arrowstyle="-|>", color=INK, lw=0.7, mutation_scale=6))
ax.text(3.25, 1.38, "[14, 16]: the same 14 vectors, with what the two blocks added", ha="center", va="bottom", fontsize=6.2, color=ACCENT, family="monospace")

# Bottom row: final normalization, unembedding, softmax, the answer.
y2, h = 0.62, 0.44
box(0.1, y2, 1.0, h, "final\nnormalization")
box(1.7, y2, 1.25, h, "unembedding", "the token table again")
box(3.55, y2, 0.8, h, "softmax")
box(4.95, y2, 0.95, h, "next word", "Mary  0.994", ACCENT)
arrow(1.12, y2 + h / 2, 1.68, y2 + h / 2, "[14, 16]")
arrow(2.97, y2 + h / 2, 3.53, y2 + h / 2, "[14, 55]")
arrow(4.37, y2 + h / 2, 4.93, y2 + h / 2, "[14, 55]")
for xm, word in ((3.25, "logits"), (4.65, "probabilities")):
    ax.text(xm, y2 + h / 2 - 0.07, word, ha="center", va="top", fontsize=6.2, color=MUTED)
ax.plot([0.1, 0.1, 4.35, 4.35], [y2 - 0.05, y2 - 0.1, y2 - 0.1, y2 - 0.05], color=GRAY, lw=0.5)
ax.text(2.225, y2 - 0.15, "Chapter 21", ha="center", va="top", fontsize=6.4, color=MUTED)
ax.text(5.425, y2 - 0.1, "read off at position 13", ha="center", va="top", fontsize=6.4, color=MUTED)
save(fig, "ch16-model.png")
