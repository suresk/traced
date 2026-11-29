"""Figures for Chapter 22."""
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
from torchvision import models
from torchvision.transforms import functional as TF

from style import ACCENT, MUTED, WIDTH, bare, save

weights = models.ResNet18_Weights.IMAGENET1K_V1
net = models.resnet18(weights=weights).eval()
image = Image.open("images/strawberries.jpg")
cropped = TF.center_crop(TF.resize(image, 256), 224)
t = TF.to_tensor(cropped)
x = weights.transforms()(image).unsqueeze(0)
photo = np.array(cropped)
W = net.conv1.weight.detach()

# 22.1 The 64 filters of the first layer, each scaled to fill the color range.
fig, ax = plt.subplots(4, 16, figsize=(WIDTH, 1.62))
for i, a_ in enumerate(ax.flat):
    f = W[i]
    f = (f - f.min()) / (f.max() - f.min())
    a_.imshow(f.permute(1, 2, 0).numpy(), interpolation="nearest")
    bare(a_)
    if i in (28, 33):
        for sp in a_.spines.values():
            sp.set_visible(True)
            sp.set_color("#111111")
            sp.set_linewidth(1.1)
fig.subplots_adjust(left=0.003, right=0.997, top=0.99, bottom=0.01, wspace=0.08, hspace=0.08)
save(fig, "ch22-filters.png")

# 22.2 The photograph and the outputs of two first-layer filters.
with torch.no_grad():
    a = net.conv1(x)[0]
fig, ax = plt.subplots(1, 3, figsize=(5.6, 2.1))
ax[0].imshow(photo)
ax[0].set_xlabel("the input, 224 × 224", color=MUTED, labelpad=4)
for a_, k, name in ((ax[1], 28, "filter 28: red minus green"), (ax[2], 33, "filter 33: green minus red and blue")):
    lim = a[k].abs().max().item()
    a_.imshow(a[k], cmap="RdBu_r", vmin=-lim, vmax=lim)
    a_.set_xlabel(name, color=MUTED, labelpad=4)
for a_ in ax:
    bare(a_)
fig.subplots_adjust(left=0.005, right=0.995, top=0.995, bottom=0.11, wspace=0.05)
save(fig, "ch22-first.png")

# 22.3 Four feature maps from each stage.
with torch.no_grad():
    h = net.maxpool(net.relu(net.bn1(net.conv1(x))))
    stages = [("conv1, pool  56 × 56", h)]
    for name, size in (("layer1", 56), ("layer2", 28), ("layer3", 14), ("layer4", 7)):
        h = getattr(net, name)(h)
        stages.append((f"{name}  {size} × {size}", h))
    maps = h
fig, ax = plt.subplots(5, 6, figsize=(4.6, 3.12))
for r, (name, h) in enumerate(stages):
    order = h[0].mean(dim=(1, 2)).argsort(descending=True)[:6]
    for c, k in enumerate(order.tolist()):
        ax[r, c].imshow(h[0, k], cmap="gray", vmin=0, vmax=h[0, k].max().item())
        bare(ax[r, c])
    ax[r, 0].set_ylabel(name, rotation=0, ha="right", va="center", fontsize=6.4, color=MUTED, labelpad=5)
fig.subplots_adjust(left=0.25, right=0.995, top=0.995, bottom=0.005, wspace=0.06, hspace=0.09)
save(fig, "ch22-stages.png")

# 22.4 Where the evidence for "strawberry" is: the class map and the pixel gradient.
w = net.fc.weight[949].detach()
cam = (w.view(512, 1, 1) * maps[0]).sum(dim=0)
big = F.interpolate(cam.view(1, 1, 7, 7), size=224, mode="bilinear", align_corners=False)[0, 0]
pixels = x.clone().requires_grad_()
net(pixels)[0, 949].backward()
sal = pixels.grad[0].abs().amax(dim=0)
fig, ax = plt.subplots(1, 4, figsize=(WIDTH, 1.78))
ax[0].imshow(photo)
ax[0].set_xlabel("the input", color=MUTED, labelpad=4)
ax[1].imshow(cam, cmap="inferno")
ax[1].set_xlabel("class map, 7 × 7", color=MUTED, labelpad=4)
ax[2].imshow(photo)
ax[2].imshow(big, cmap="inferno", alpha=0.55)
ax[2].set_xlabel("class map over the input", color=MUTED, labelpad=4)
ax[3].imshow(sal, cmap="gray", vmin=0, vmax=sal.quantile(0.995).item())
ax[3].set_xlabel("gradient at each pixel", color=MUTED, labelpad=4)
for a_ in ax:
    bare(a_)
fig.subplots_adjust(left=0.005, right=0.995, top=0.99, bottom=0.13, wspace=0.05)
save(fig, "ch22-where.png")
