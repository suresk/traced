"""Figures for Chapter 19."""
import math
import sys

import matplotlib.pyplot as plt
import torch

sys.path.insert(0, "chapters")
from gpt import GPT  # noqa: E402
from words import VOCAB, encode  # noqa: E402
from style import ACCENT, MUTED, WIDTH, save  # noqa: E402

model = GPT(55, 16, 2, 2, 16)
model.load_state_dict(torch.load("weights/lm.pt"))
model.eval()
ids = torch.tensor(encode("When Mary and John went to the store, John gave a drink to"))
toks = [VOCAB[i] for i in ids]
block = model.blocks[0]
with torch.no_grad():
    u = block.ln1(model.tok(ids) + model.pos(torch.arange(14)))
    model(ids.view(1, 14))
W, bias = block.attn.qkv.weight.detach(), block.attn.qkv.bias.detach()
S = (u @ W[0:8].T + bias[0:8]) @ (u @ W[16:24].T + bias[16:24]).T / math.sqrt(8)
future = torch.triu(torch.ones(14, 14, dtype=torch.bool), diagonal=1)
A = block.attn.weights[0]


def frame(ax, labels=True):
    ax.set_xticks(range(14), toks if labels else [], rotation=90, fontsize=5.6)
    ax.set_yticks(range(14), toks if labels else [], fontsize=5.6)
    ax.tick_params(length=0, pad=1.5)
    for sp in ax.spines.values():
        sp.set_color("#c4cad0")
        sp.set_visible(True)


# 19.1 Scores, the mask, and the weights for head 0.
fig, ax = plt.subplots(1, 3, figsize=(WIDTH, 2.45))
ax[0].imshow(S, cmap="RdBu_r", vmin=-8, vmax=8)
ax[0].set_title("scores  S", color=MUTED)
ax[1].imshow(future, cmap="Greys", vmin=0, vmax=1.6)
ax[1].set_title("the mask: positions after the query", color=MUTED)
ax[2].imshow(A[0], cmap="Oranges", vmin=0, vmax=1)
ax[2].set_title("weights after masking and softmax", color=MUTED)
frame(ax[0])
frame(ax[1], labels=False)
frame(ax[2], labels=False)
ax[0].set_ylabel("query: the position reading", fontsize=6.4)
ax[0].set_xlabel("key: the position read", fontsize=6.4)
fig.tight_layout(pad=0.4, w_pad=0.8)
save(fig, "ch19-mask.png")

# 19.2 The attention weights of both heads of the first block.
fig, ax = plt.subplots(1, 2, figsize=(5.6, 3.05))
for h in range(2):
    ax[h].imshow(A[h], cmap="Oranges", vmin=0, vmax=1)
    ax[h].set_title(f"head {h}", color=MUTED)
    frame(ax[h])
fig.tight_layout(pad=0.4, w_pad=1.2)
save(fig, "ch19-heads.png")
