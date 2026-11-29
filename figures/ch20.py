"""Figures for Chapter 20."""
import sys

import matplotlib.pyplot as plt
import torch
import torch.nn.functional as F
from matplotlib.patches import FancyBboxPatch

sys.path.insert(0, "chapters")
from gpt import GPT  # noqa: E402
from words import VOCAB, encode  # noqa: E402
from style import ACCENT, MUTED, TEAL, VIOLET, WIDTH, save  # noqa: E402

model = GPT(55, 16, 2, 2, 16)
model.load_state_dict(torch.load("weights/lm.pt"))
model.eval()
ids = torch.tensor(encode("When Mary and John went to the store, John gave a drink to"))
toks = [VOCAB[i] for i in ids]
with torch.no_grad():
    model(ids.view(1, 14))

# 20.1 One block: the stream, and the two things added to it.
Wd, Hd = WIDTH, 1.75
fig = plt.figure(figsize=(Wd, Hd))
ax = fig.add_axes([0, 0, 1, 1])
ax.set_xlim(0, Wd)
ax.set_ylim(0, Hd)
ax.axis("off")
y = 0.42
ax.annotate("", xy=(Wd - 0.1, y), xytext=(0.1, y), arrowprops=dict(arrowstyle="-|>", color="#1d2329", lw=1.4, mutation_scale=9))
ax.text(0.12, y - 0.16, "x", fontsize=8, fontweight="bold")
ax.text(Wd - 0.12, y - 0.16, "to the next block", fontsize=6.4, color=MUTED, ha="right")
ax.text(Wd / 2, y - 0.2, "the residual stream, [T, 16]", fontsize=6.6, color=MUTED, ha="center")


def branch(x0, names, colors, plus_x):
    w, h, gap = 0.82, 0.36, 0.14
    ax.annotate("", xy=(x0 + 0.1, 1.18), xytext=(x0 - 0.22, y), arrowprops=dict(arrowstyle="-", color="#1d2329", lw=0.7,
                connectionstyle="angle,angleA=90,angleB=0,rad=6"))
    xs = x0 + 0.1
    for name, color in zip(names, colors):
        ax.add_patch(FancyBboxPatch((xs, 1.0), w, h, boxstyle="round,pad=0.01,rounding_size=0.04", fc="white", ec=color, lw=0.9))
        ax.text(xs + w / 2, 1.18, name, ha="center", va="center", fontsize=6.6)
        xs += w + gap
        if name != names[-1]:
            ax.annotate("", xy=(xs - 0.01, 1.18), xytext=(xs - gap + 0.01, 1.18), arrowprops=dict(arrowstyle="-|>", color="#1d2329", lw=0.7, mutation_scale=6))
    ax.annotate("", xy=(plus_x, y + 0.1), xytext=(xs - gap + 0.01, 1.18), arrowprops=dict(arrowstyle="-|>", color="#1d2329", lw=0.7, mutation_scale=6,
                connectionstyle="angle,angleA=0,angleB=90,rad=6"))
    ax.add_patch(plt.Circle((plus_x, y), 0.085, fc="white", ec=ACCENT, lw=1.0, zorder=3))
    ax.text(plus_x, y, "+", ha="center", va="center", fontsize=9, color=ACCENT, zorder=4)


branch(0.5, ["layer norm", "attention"], ["#9aa5ad", TEAL], 2.75)
branch(3.3, ["layer norm", "MLP"], ["#9aa5ad", VIOLET], 5.55)
ax.text(1.5, 1.52, "reads every position", fontsize=6.2, color=TEAL, ha="center")
ax.text(4.3, 1.52, "works on each position alone", fontsize=6.2, color=VIOLET, ha="center")
save(fig, "ch20-block.png")

# 20.2 ReLU and GELU.
z = torch.linspace(-4, 3, 300)
fig, ax = plt.subplots(figsize=(3.4, 1.95))
ax.plot(z, F.relu(z), color=MUTED, lw=1.0, ls="--", label="ReLU")
ax.plot(z, F.gelu(z, approximate="tanh"), color=ACCENT, lw=1.4, label="GELU")
ax.axhline(0, color=MUTED, lw=0.3)
ax.axvline(0, color=MUTED, lw=0.3)
ax.set_xlabel("value before")
ax.set_ylabel("value after")
ax.legend(frameon=False, loc="upper left")
ax.set_yticks([0, 1, 2, 3])
fig.tight_layout(pad=0.4)
save(fig, "ch20-gelu.png")

# 20.3 What the final "to" reads, in each of the four heads.
fig, ax = plt.subplots(4, 1, figsize=(WIDTH, 3.3), sharex=True)
k = 0
for layer in range(2):
    A = model.blocks[layer].attn.weights[0]
    for head in range(2):
        w = A[head, 13]
        best = w.argmax().item()
        ax[k].bar(range(14), w, color=[ACCENT if t == best else "#c9d0d6" for t in range(14)], width=0.72)
        ax[k].set_ylim(0, 1.15)
        ax[k].set_yticks([0, 1])
        ax[k].text(13.45, 0.86, f"head {layer}.{head}", fontsize=6.6, color=MUTED, ha="right")
        ax[k].text(best, w[best].item() + 0.03, f"{w[best].item():.2f}", ha="center", va="bottom", fontsize=6.2, color=ACCENT)
        ax[k].tick_params(axis="x", length=0)
        ax[k].spines["bottom"].set_color("#c4cad0")
        k += 1
ax[3].set_xticks(range(14), toks, fontsize=6.6)
fig.tight_layout(pad=0.4, h_pad=0.5)
save(fig, "ch20-reads.png")

# The measurements of the chapter's script, for the next two figures.
import contextlib  # noqa: E402
import io  # noqa: E402

ch = {"__name__": "figure"}
with contextlib.redirect_stdout(io.StringIO()):
    exec(open("chapters/ch20.py").read(), ch)
HEADS = [(0, 0), (0, 1), (1, 0), (1, 1)]
READS = ["attends to the giver", "attends to “and”", "attends to the first name", "attends to the second name"]

# 20.4 Removing a head two ways: zeroing its output, and replacing it with its average.
fig, ax = plt.subplots(figsize=(WIDTH, 2.25))
for i, h in enumerate(HEADS):
    z, m = ch["acc_zero"][h], ch["acc_mean"][h]
    ax.bar(i - 0.19, z, width=0.34, color="#9aa5ad", label="output set to zero" if i == 0 else None)
    ax.bar(i + 0.19, m, width=0.34, color=ACCENT, label="output replaced by its average" if i == 0 else None)
    ax.text(i - 0.19, z + 0.02, f"{z:.2f}", ha="center", va="bottom", fontsize=6.4, color=MUTED)
    ax.text(i + 0.19, m + 0.02, f"{m:.2f}", ha="center", va="bottom", fontsize=6.4, color=ACCENT)
ax.axhline(ch["intact"], color=TEAL, lw=0.6, ls="--")
ax.text(3.62, ch["intact"] + 0.02, "the intact model", fontsize=6.2, color=TEAL, ha="right", va="bottom")
ax.set_xticks(range(4), [f"head {l}.{h}\n{r}" for (l, h), r in zip(HEADS, READS)], fontsize=6.6)
ax.tick_params(axis="x", length=0)
ax.set_ylim(0, 1.3)
ax.set_yticks([0, 0.5, 1])
ax.set_ylabel("share of 2,000 sentences\nanswered correctly")
ax.legend(frameon=False, loc="upper left", ncol=2, fontsize=6.6, bbox_to_anchor=(0.0, 1.02))
fig.tight_layout(pad=0.4)
save(fig, "ch20-ablate.png")

# 20.5 Patching: one head's output copied from another run.
Wd, Hd = WIDTH, 1.75
fig = plt.figure(figsize=(Wd, Hd))
ax = fig.add_axes([0, 0, 1, 1])
ax.set_xlim(0, Wd)
ax.set_ylim(0, Hd)
ax.axis("off")
x0, step = 0.72, 0.335


def sentence(y, words, label, diff):
    ax.text(0.08, y, label, fontsize=6.6, color=MUTED, va="center")
    for t, word in enumerate(words):
        hot = t == diff
        ax.text(x0 + t * step, y, word, fontsize=6.4, ha="center", va="center", color=ACCENT if hot else "#1d2329",
                fontweight="bold" if hot else "normal")


def output(y, color):
    xc = x0 + 13 * step
    ax.add_patch(FancyBboxPatch((xc - 0.36, y - 0.1), 0.72, 0.2, boxstyle="round,pad=0.01,rounding_size=0.03", fc="white", ec=color, lw=0.9))
    ax.text(xc, y, "head 0.0 wrote", fontsize=5.8, ha="center", va="center", color=color)
    return xc


donor = toks[:9] + ["Mary"] + toks[10:]
sentence(1.55, donor, "donor run", 9)
xc = output(1.27, ACCENT)
sentence(0.2, toks, "our run", 9)
output(0.48, "#9aa5ad")
ax.annotate("", xy=(xc, 0.6), xytext=(xc, 1.15), arrowprops=dict(arrowstyle="-|>", color=ACCENT, lw=1.0, mutation_scale=8))
ax.text(xc - 0.1, 0.875, "copied into our run,\nat position 13 only", fontsize=6.2, color=ACCENT, ha="right", va="center")
p1 = ch["run"](ch["one"])[0][0].softmax(dim=0)
p2 = ch["run"](ch["one"], {(0, 0): ch["run"](ch["mary_gave"])[1][:, 0, 0]})[0][0].softmax(dim=0)
mary, john = ch["ID"]["Mary"], ch["ID"]["John"]
ax.text(2.9, 0.875, f"our run alone:  Mary {p1[mary].item():.3f}\nour run with the copy:  John {p2[john].item():.3f}", fontsize=6.6, ha="right", va="center",
        color="#1d2329", linespacing=1.5)
save(fig, "ch20-patch.png")
