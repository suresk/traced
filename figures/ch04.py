"""Figures for Chapter 4."""
import matplotlib.pyplot as plt
import torch
from torchvision import datasets

from style import ACCENT, MUTED, TEAL, WIDTH, save

test = datasets.MNIST("data", train=False, download=True)
Xt = (test.data.float() / 255).flatten(start_dim=1)
params = torch.load("weights/linear.pt")
St = Xt @ params["weight"].T + params["bias"]
s = St[0]
GRAY = "#9aa5ad"
colors = [ACCENT if d == 7 else GRAY for d in range(10)]


def bars(ax, values, title, fmt, ylim=None):
    ax.bar(range(10), values, color=colors, width=0.72)
    ax.axhline(0, color=MUTED, lw=0.5)
    ax.set_xticks(range(10))
    ax.tick_params(axis="x", length=0)
    ax.spines["bottom"].set_visible(False)
    ax.set_title(title, color=MUTED)
    if ylim:
        ax.set_ylim(*ylim)
    for d in (3, 7, 9):
        v = values[d].item()
        ax.text(d, v, fmt.format(v), ha="center", va="bottom", fontsize=6, color=ACCENT if d == 7 else MUTED)


# 4.1 Scores, their exponentials, and the normalized result.
fig, ax = plt.subplots(1, 3, figsize=(WIDTH, 1.75))
e = torch.exp(s)
bars(ax[0], s, "scores  s", "{:.2f}", (-9, 11.5))
bars(ax[1], e, "exp(s)", "{:,.0f}", (0, 12500))
bars(ax[2], e / e.sum(), "exp(s) / sum", "{:.4f}", (0, 1.15))
ax[1].set_yticks([0, 5000, 10000], ["0", "5,000", "10,000"])
fig.tight_layout(pad=0.4, w_pad=1.2)
save(fig, "ch04-softmax.png")

# 4.2 Two classes: the probability of the first as a function of the score difference.
d = torch.linspace(-8, 8, 321)
fig, ax = plt.subplots(figsize=(3.6, 1.75))
ax.plot(d, torch.sigmoid(d), color=ACCENT, lw=1.3)
ax.axhline(0.5, color=MUTED, lw=0.4, ls=":")
ax.axvline(0, color=MUTED, lw=0.4, ls=":")
for x in (2.0, 5.67):
    y = torch.sigmoid(torch.tensor(x)).item()
    ax.plot([x], [y], "o", color=TEAL, ms=3)
    ax.annotate(f"{y:.4f}", (x, y), textcoords="offset points", xytext=(4, -9), fontsize=6.3, color=TEAL)
ax.set_xlabel("logit difference  $s_a - s_b$")
ax.set_ylabel("probability of a")
ax.set_xticks([-8, -4, 0, 4, 8])
ax.set_yticks([0, 0.5, 1])
fig.tight_layout(pad=0.4)
save(fig, "ch04-sigmoid.png")

# 4.3 Temperature.
fig, ax = plt.subplots(1, 4, figsize=(WIDTH, 1.5), sharey=True)
for a_, T in zip(ax, (0.5, 1.0, 2.0, 5.0)):
    q = torch.softmax(s / T, dim=0)
    a_.bar(range(10), q, color=colors, width=0.72)
    a_.set_xticks(range(10))
    a_.tick_params(axis="x", length=0, labelsize=5.8)
    a_.set_ylim(0, 1.12)
    a_.set_title(f"T = {T:g}", color=MUTED)
    a_.text(7, q[7].item(), f"{q[7].item():.4f}", ha="center", va="bottom", fontsize=6, color=ACCENT)
ax[0].set_yticks([0, 0.5, 1])
fig.tight_layout(pad=0.4, w_pad=0.9)
save(fig, "ch04-temperature.png")

# 4.4 How confident the classifier is when it is right and when it is wrong.
Pt = torch.softmax(St, dim=1)
conf, pred = Pt.max(dim=1)
correct = pred == test.targets
fig, ax = plt.subplots(1, 2, figsize=(5.4, 1.75))
bins = torch.linspace(0, 1, 21).tolist()
ax[0].hist(conf[correct].tolist(), bins=bins, color=TEAL)
ax[0].set_title(f"{int(correct.sum()):,} right answers", color=TEAL)
ax[1].hist(conf[~correct].tolist(), bins=bins, color=ACCENT)
ax[1].set_title(f"{int((~correct).sum()):,} wrong answers", color=ACCENT)
for a_ in ax:
    a_.set_xlabel("probability given to the chosen class")
    a_.set_xticks([0, 0.25, 0.5, 0.75, 1])
ax[0].set_ylabel("test images")
fig.tight_layout(pad=0.4, w_pad=1.5)
save(fig, "ch04-confidence.png")
print(int((conf[~correct] > 0.9).sum()), int((conf[correct] > 0.9).sum()), conf.min().item())
