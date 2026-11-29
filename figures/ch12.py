"""Figures for Chapter 12."""
import sys

import matplotlib.pyplot as plt
import torch
import torch.nn.functional as F
from torchvision import datasets

sys.path.insert(0, "chapters")
from cnn import Net  # noqa: E402
from style import ACCENT, MUTED, TEAL, bare, diverging, grid, row, save, save_html  # noqa: E402

test = datasets.MNIST("data", train=False, download=True)
x = (test.data[406:407].double() / 255).unsqueeze(1)
y = test.targets[406:407]
model = Net()
model.load_state_dict(torch.load("weights/cnn.pt"))
model.double()
w = model.conv1.weight
w0 = w[7, 0, 2, 2].item()


def loss_at(value):
    with torch.no_grad():
        w[7, 0, 2, 2] = value
        result = F.cross_entropy(model(x), y).item()
        w[7, 0, 2, 2] = w0
    return result


F.cross_entropy(model(x), y).backward()
g = w.grad[7, 0, 2, 2].item()
base = loss_at(w0)

# 12.1 The loss as this one weight varies, with the tangent at its trained value.
vals = torch.linspace(w0 - 1.6, w0 + 1.2, 281).tolist()
fig, ax = plt.subplots(figsize=(4.3, 2.4))
ax.plot(vals, [loss_at(v) for v in vals], color=ACCENT, lw=1.3)
ax.plot([w0 - 0.9, w0 + 0.7], [base - 0.9 * g, base + 0.7 * g], color=TEAL, lw=0.9, ls="--")
ax.plot([w0], [base], "o", color=TEAL, ms=3.5, zorder=3)
ax.annotate(f"trained value {w0:.4f}\nloss {base:.4f}, slope {g:.4f}", (w0, base), textcoords="offset points", xytext=(8, -16),
            fontsize=6.4, color=TEAL)
ax.set_xlabel("value of the weight  conv1.weight[7, 0, 2, 2]")
ax.set_ylabel("loss on image 406")
fig.tight_layout(pad=0.4)
save(fig, "ch12-curve.png")

# 12.2 The slope of that curve near the trained value: flat stretches and jumps.
def slope_at(value):
    return (loss_at(value + 1e-6) - loss_at(value)) / 1e-6


deltas = torch.linspace(-0.25, 0.1, 1401).tolist()
slopes = [slope_at(w0 + d) for d in deltas]
fig, ax = plt.subplots(figsize=(4.3, 2.0))
ax.plot(deltas, slopes, ".", color=ACCENT, ms=1.1)
ax.plot([0], [g], "o", color=TEAL, ms=3.5, zorder=3)
ax.annotate(f"trained value\nslope {g:.4f}", (0, g), textcoords="offset points", xytext=(7, 9), fontsize=6.4, color=TEAL)
ax.set_xlabel("change to the weight")
ax.set_ylabel("slope of the loss there")
ax.set_xlim(-0.26, 0.11)
fig.tight_layout(pad=0.4)
save(fig, "ch12-slope.png")

# 12.3 The gradient of the loss with respect to the 72 first-layer weights.
rows = []
for r in range(2):
    rows.append(row(*[grid(w.grad[c, 0], fmt="{:+.2f}", color=lambda v: diverging(v, 1.0), cls="mid", headers=False,
                           mark={(2, 2)} if c == 7 else (), label=f"filter {c}") for c in range(4 * r, 4 * r + 4)]))
save_html('<div class="grid-stack" style="gap:12pt">' + "".join(rows) + "</div>", "ch12-gradient.html")
