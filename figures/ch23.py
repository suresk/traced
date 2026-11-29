"""Figures for Chapter 23."""
import sys

import matplotlib.pyplot as plt
import tiktoken
import torch

sys.path.insert(0, "chapters")
from gpt2 import load_gpt2  # noqa: E402
from style import ACCENT, MUTED, TEAL, VIOLET, WIDTH, save  # noqa: E402

torch.set_grad_enabled(False)
model = load_gpt2()
enc = tiktoken.get_encoding("gpt2")
ids = torch.tensor(enc.encode("When Mary and John went to the store, John gave a drink to"))
toks = [enc.decode([i]).strip() for i in ids]
MARY, JOHN, THEM = (enc.encode(w)[0] for w in (" Mary", " John", " them"))
E = model.tok.weight

# 23.1 Four heads at the last position.
model(ids.view(1, 14))  # leaves each head's attention weights in the model
heads = [(8, 6), (8, 10), (9, 6), (10, 7)]
fig, ax = plt.subplots(4, 1, figsize=(WIDTH, 3.3), sharex=True)
for a_, (layer, head) in zip(ax, heads):
    w = model.blocks[layer].attn.weights[0, head, 13]
    best = w.argmax().item()
    a_.bar(range(14), w, color=[ACCENT if t == best else "#c9d0d6" for t in range(14)], width=0.72)
    a_.set_ylim(0, 1.15)
    a_.set_yticks([0, 1])
    a_.text(13.45, 0.86, f"head {layer}.{head}", fontsize=6.6, color=MUTED, ha="right")
    a_.text(best, w[best].item() + 0.03, f"{w[best].item():.2f}", ha="center", va="bottom", fontsize=6.2, color=ACCENT)
    a_.tick_params(axis="x", length=0)
    a_.spines["bottom"].set_color("#c4cad0")
ax[3].set_xticks(range(14), toks, fontsize=6.6)
fig.tight_layout(pad=0.4, h_pad=0.5)
save(fig, "ch23-heads.png")

# 23.2 Each head's push on the lead of Mary over John, at the last position.
import math  # noqa: E402

import torch.nn.functional as F  # noqa: E402

T = 14
x = model.tok(ids) + model.pos(torch.arange(T))
future = torch.triu(torch.ones(T, T, dtype=torch.bool), diagonal=1)
outs = []
for b in model.blocks:
    q, k, v = b.attn.qkv(b.ln1(x)).view(T, 3, 12, 64).permute(1, 2, 0, 3)
    out = (q @ k.transpose(-2, -1) / math.sqrt(64)).masked_fill(future, -math.inf).softmax(dim=-1) @ v
    outs.append(out)
    x = x + b.attn.proj(out.transpose(0, 1).reshape(T, 768))
    x = x + b.proj(F.gelu(b.fc(b.ln2(x)), approximate="tanh"))
toward = model.ln.weight * (E[MARY] - E[JOHN]) / x[-1].std(unbiased=False)
toward = toward - toward.mean()
push = torch.zeros(12, 12)
for layer, b in enumerate(model.blocks):
    for head in range(12):
        solo = torch.zeros(12, 64)
        solo[head] = outs[layer][head, -1]
        push[layer, head] = (solo.reshape(768) @ b.attn.proj.weight.T) @ toward
fig, ax = plt.subplots(figsize=(4.0, 3.3))
im = ax.imshow(push, cmap="RdBu_r", vmin=-1.2, vmax=1.2)
ax.set_xticks(range(12))
ax.set_yticks(range(12))
ax.set_xlabel("head")
ax.set_ylabel("block")
ax.tick_params(length=0)
for s_ in ax.spines.values():
    s_.set_visible(False)
for (layer, head), dx in (((9, 6), 0), ((10, 0), 0), ((10, 7), 0), ((11, 10), 0)):
    ax.text(head, layer, f"{push[layer, head].item():+.1f}", ha="center", va="center", fontsize=5.8,
            color="white")
bar = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
bar.outline.set_visible(False)
bar.ax.tick_params(length=0)
bar.set_label("push toward Mary (red) or John (blue)")
fig.subplots_adjust(left=0.13, right=0.84, top=0.985, bottom=0.14)
save(fig, "ch23-push.png")
