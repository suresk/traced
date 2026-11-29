"""Figures for Chapter 21."""
import math
import sys

import matplotlib.pyplot as plt
import torch
import torch.nn.functional as F

sys.path.insert(0, "chapters")
from gpt import GPT  # noqa: E402
from words import ID, VOCAB, encode  # noqa: E402
from style import ACCENT, MUTED, TEAL, WIDTH, save  # noqa: E402

torch.set_grad_enabled(False)
model = GPT(55, 16, 2, 2, 16)
model.load_state_dict(torch.load("weights/lm.pt"))
model.eval()
text = "When Mary and John went to the store, John gave a drink to"
ids = torch.tensor(encode(text))
toks = [VOCAB[i] for i in ids]
E = model.tok.weight
stream = [model.tok(ids) + model.pos(torch.arange(14))]
for block in model.blocks:
    stream.append(block(stream[-1].view(1, 14, 16))[0])

# 21.1 The answer forming: the top tokens at the last position after each stage.
fig, ax = plt.subplots(1, 3, figsize=(WIDTH, 1.95), sharey=True)
for a_, x, name in zip(ax, stream, ("after the embeddings", "after block 0", "after block 1")):
    q = torch.softmax(model.ln(x[13]) @ E.T, dim=0)
    top = q.topk(6)
    words = [VOCAB[i] for i in top.indices]
    a_.bar(range(6), top.values, color=[ACCENT if w == "Mary" else "#9aa5ad" for w in words], width=0.7)
    a_.set_xticks(range(6), words, rotation=45, ha="right", fontsize=6.4)
    a_.tick_params(axis="x", length=0, pad=1)
    a_.set_title(name, color=MUTED)
    a_.set_ylim(0, 1.1)
    a_.text(0, top.values[0].item() + 0.02, f"{top.values[0].item():.3f}", ha="center", va="bottom", fontsize=6.2, color=MUTED)
ax[0].set_ylabel("probability")
ax[0].set_yticks([0, 0.5, 1])
fig.tight_layout(pad=0.4, w_pad=1.0)
save(fig, "ch21-lens.png")

# 21.2 The loss at each position of the finished sentence, with the least possible loss
# for each prediction, from the generator's own probabilities (as in the chapter's script).
import contextlib  # noqa: E402
import io  # noqa: E402

ch = {"__name__": "figure"}
with contextlib.redirect_stdout(io.StringIO()):
    exec(open("chapters/ch21.py").read(), ch)
full = torch.tensor(encode(text + " Mary."))
out = model(full[:-1].view(1, 15))[0]
losses = F.cross_entropy(out, full[1:], reduction="none")
target = [VOCAB[i] for i in full[1:]]
row = full.tolist()
least = [-math.log(ch["prefix"][tuple(row[:k + 1])] / ch["prefix"][tuple(row[:k])]) for k in range(1, 16)]
fig, ax = plt.subplots(figsize=(WIDTH, 1.76))
ax.bar(range(15), losses, color=[ACCENT if v > 0.3 else TEAL for v in losses.tolist()], width=0.7)
for t, v in enumerate(least):
    if v > 0.01:
        ax.plot([t - 0.42, t + 0.42], [v, v], color="#1d2329", lw=1.0)
ax.plot([], [], color="#1d2329", lw=1.0, label="the least a predictor can average at this prediction")
ax.legend(frameon=False, loc="upper right", fontsize=6.6)
ax.set_xticks(range(15), target, rotation=45, ha="right", fontsize=6.6)
ax.tick_params(axis="x", length=0, pad=1)
ax.set_ylim(0, 3.3)
ax.set_ylabel("loss")
ax.set_xlabel("the token to be predicted")
fig.tight_layout(pad=0.4)
save(fig, "ch21-loss.png")

# 21.3 The training run.
history = torch.load("weights/lm-history.pt")
c = torch.cumsum(torch.cat([torch.zeros(1), history]), dim=0)
smooth = (c[50:] - c[:-50]) / 50
fig, ax = plt.subplots(figsize=(4.4, 1.58))
ax.plot(range(len(history)), history, color="#e8b79f", lw=0.35)
ax.plot(range(49, len(history)), smooth, color=ACCENT, lw=1.1)
ax.axhline(ch["floor"], color=TEAL, lw=0.6, ls="--")
ax.text(5900, 0.72, f"the least possible on this training text, {ch['floor']:.2f}", fontsize=6.2, color=TEAL, ha="right",
        va="bottom")
ax.set_yscale("log")
ax.set_xlabel("step")
ax.set_ylabel("loss on the batch")
fig.tight_layout(pad=0.4)
save(fig, "ch21-training.png")

# 21.4 Every tensor between the sentence and the answer: the counterpart of Figure 10.1.
from matplotlib.colors import PowerNorm  # noqa: E402
from matplotlib.patches import Rectangle  # noqa: E402
from words import NAMES, PLACES, THINGS  # noqa: E402

Wd, Hd = WIDTH, 5.65
fig = plt.figure(figsize=(Wd, Hd))
L, CW = 1.42, 0.285  # left edge of the pictures and the width of one position, in inches


def axes(l, b, w, h):
    return fig.add_axes([l / Wd, b / Hd, w / Wd, h / Hd])


def label(y, name, shape, *counts):
    fig.text(0.04 / Wd, y / Hd, name, fontsize=7.4, color="#1d2329", va="center", fontweight="bold")
    fig.text(0.04 / Wd, (y - 0.15) / Hd, shape, fontsize=6.6, color=MUTED, va="center", family="monospace")
    for n, count in enumerate(counts):
        fig.text(0.04 / Wd, (y - 0.29 - 0.13 * n) / Hd, count, fontsize=6.4, color=MUTED, va="center")


def plain(a_):
    a_.set_xticks([])
    a_.set_yticks([])
    for sp in a_.spines.values():
        sp.set_visible(False)


y = Hd - 0.5
a_ = axes(L, y, 14 * CW, 0.42)
a_.set_xlim(-0.5, 13.5)
a_.set_ylim(0, 1)
plain(a_)
for t in range(14):
    a_.text(t, 0.7, toks[t], ha="center", va="center", fontsize=6.6, color=ACCENT if t == 13 else "#1d2329",
            fontweight="bold" if t == 13 else "normal")
    a_.text(t, 0.2, str(ids[t].item()), ha="center", va="center", fontsize=6.2, color=MUTED, family="monospace")
label(y + 0.33, "the sentence", "[14]", "14 token ids")

SH = 0.78
for x, name, count in zip(stream, ("token + position", "after block 0", "after block 1"),
                          ("224 values", "224 values", "224 values")):
    y -= SH + 0.17
    a_ = axes(L, y, 14 * CW, SH)
    a_.imshow(x.T, cmap="RdBu_r", vmin=-4, vmax=4, aspect="auto")
    a_.add_patch(Rectangle((12.5, -0.5), 1, 16, fill=False, ec=ACCENT, lw=1.0, clip_on=False))
    plain(a_)
    label(y + SH - 0.2, name, "[14, 16]", count)

order = [ID[w] for w in NAMES + PLACES + THINGS] + [i for i, w in enumerate(VOCAB) if w not in NAMES + PLACES + THINGS]
P = torch.softmax(model(ids.view(1, 14))[0], dim=1)
PH = 1.75
y -= PH + 0.24
a_ = axes(L, y, 14 * CW, PH)
a_.imshow(P[:, order].T, cmap="Oranges", norm=PowerNorm(0.5, 0, 1), aspect="auto")
a_.add_patch(Rectangle((12.5, -0.5), 1, 55, fill=False, ec=ACCENT, lw=1.0, clip_on=False))
for edge in (15.5, 23.5, 31.5):
    a_.axhline(edge, color="#c4cad0", lw=0.4)
plain(a_)
for sp in a_.spines.values():
    sp.set_visible(True)
    sp.set_color("#c4cad0")
for mid, group in ((7.5, "16 names"), (19.5, "8 places"), (27.5, "8 things"), (43, "23 other words")):
    a_.text(13.75, mid, group, fontsize=6.2, color=MUTED, va="center", ha="left")
mary = order.index(ID["Mary"])
a_.annotate(f"Mary {P[13, ID['Mary']].item():.3f}", xy=(12.5, mary), xytext=(10.9, mary + 5.5), fontsize=6.6, color=ACCENT,
            ha="right", va="center", arrowprops=dict(arrowstyle="-", color=ACCENT, lw=0.6))
label(y + PH - 0.2, "norm, unembed, softmax", "[14, 55]", "55 probabilities at", "each of 14 positions")
a_.set_xticks(range(14), toks, fontsize=6.2)
a_.tick_params(axis="x", length=0, pad=2, colors=MUTED)
save(fig, "ch21-forward.png")
