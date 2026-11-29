"""Chapter 2: Color is three grids.

Run it from the code/ directory: python chapters/ch02.py
"""

# @listing open
from PIL import Image

image = Image.open("images/strawberries.jpg")
print(image.size, image.mode)
# @end

# @listing array
import numpy as np

a = np.array(image)
print(a.shape, a.dtype)
print(a[260, 200])
# @end

assert a.size == 602_112 and a[260, 200].tolist() == [216, 17, 20]

# @listing small
small = image.resize((56, 56), Image.BOX)
s = np.array(small)
print(s.shape)
print(s[13, 28])
print(a[104:112, 224:232].mean(axis=(0, 1)))
# @end

assert s.size == 9408 and s[13, 28].tolist() == [150, 146, 62]

# @listing pixels
print(s[30, 25], s[16, 32], s[41, 8], s[51, 26])
# @end

assert s[30, 25].tolist() == [224, 32, 33] and s[16, 32].tolist() == [180, 190, 139]
assert s[41, 8].tolist() == [252, 233, 237] and s[51, 26].tolist() == [36, 7, 7]
assert 256**3 == 16_777_216

# @listing tensor
import torch

t = torch.from_numpy(s).permute(2, 0, 1).float() / 255
print(t.shape, t.dtype)
print(t[:, 30, 25])
# @end

# What the prose says about Figure 2.3. The red plane is bright nearly everywhere (above
# 0.5 at 87 percent of the pixels) and the green plane dark nearly everywhere (below 0.25
# at 85 percent). Green and blue are nearly copies of each other and red differs from both:
# correlations 0.87 (green/blue), 0.08 (red/green), 0.30 (red/blue).
assert (t[0] > 0.5).float().mean() > 0.85 and (t[1] < 0.25).float().mean() > 0.85
_c = torch.corrcoef(t.flatten(start_dim=1))
assert _c[1, 2] > 0.85 and _c[0, 1] < 0.1 and _c[0, 2] < 0.31
# Blue against green: a little brighter where green is dark (the fruit), darker where green
# is bright (the leaves). Blue is the higher of the two at 72 percent of the pixels.
_dark, _bright = t[1] < 0.25, t[1] > 0.4
assert (t[2] > t[1])[_dark].float().mean() > 0.8 and (t[2] - t[1])[_dark].mean() < 0.05
assert (t[2] < t[1])[_bright].float().mean() > 0.85 and (t[2] - t[1])[_bright].mean() < -0.15
assert abs((t[2] > t[1]).float().mean().item() - 0.72) < 0.005

# @listing planes
print(t[0, 15:21, 30:36])
# @end

# Two listings so that each tensor stays whole on its page.
# @listing planes-green
print(t[1, 15:21, 30:36])
# @end

# The block of Figure 2.4. On the leaf (rows 16 and 17, first three columns) red and green
# are close, both between 0.56 and 0.75. In the bottom two rows red is 0.76 or more and
# green 0.35 or less. Red minus green is 0.75 at the fruit pixel and -0.04 at the leaf pixel.
_r, _g = t[0, 15:21, 30:36], t[1, 15:21, 30:36]
assert _r[1:3, :3].min() > 0.56 and _g[1:3, :3].max() < 0.75 and (_r - _g)[1:3, :3].abs().max() < 0.06
assert _r[4:].min() > 0.76 and _g[4:].max() < 0.35
assert abs((t[0] - t[1])[30, 25].item() - 0.7529) < 1e-3 and abs((t[0] - t[1])[16, 32].item() + 0.0392) < 1e-3

# @listing totensor
from torchvision.transforms import functional as TF

print(torch.equal(TF.to_tensor(small), t))
# @end

# "Reshape or reorder": view gives the HWC array the shape of t and different contents.
_v = torch.from_numpy(s).view(3, 56, 56).float() / 255
assert _v.shape == t.shape and not torch.equal(_v, t)
assert torch.equal(t.permute(1, 2, 0), torch.from_numpy(s).float() / 255)
assert np.shares_memory(s, torch.from_numpy(s).numpy())  # from_numpy copies nothing

# @listing gray
w = torch.tensor([0.299, 0.587, 0.114])
gray = (w.view(3, 1, 1) * t).sum(dim=0)
print(gray.shape)
print(gray[30, 25], gray[16, 32])
# @end

# Pillow's own conversion uses the same weights (and rounds to a byte).
L = torch.from_numpy(np.array(small.convert("L"))).float() / 255
assert (gray - L).abs().max().item() < 1 / 255
assert abs(gray[30, 25].item() - 0.3511) < 5e-4 and abs(gray[16, 32].item() - 0.7106) < 5e-4
assert abs((0.299 * 224 + 0.587 * 32 + 0.114 * 33) / 255 - 0.3511) < 5e-4
assert abs((0.299 * 180 + 0.587 * 190 + 0.114 * 139) / 255 - 0.7106) < 5e-4
assert 1.95 < gray[16, 32] / gray[30, 25] < 2.1  # "twice as bright"
assert abs(w.sum().item() - 1) < 1e-6

# @listing broadcast
print(w.view(3, 1, 1).shape, t.shape)
print((w.view(3, 1, 1) * t).shape)
print((torch.zeros(64, 10) + torch.zeros(10)).shape)
# @end

# A plain [3] against [3, 56, 56] is lined up with the 56 columns and rejected.
try:
    w * t
    rejected = False
except RuntimeError:
    rejected = True
assert rejected

# @listing channel
from torchvision import datasets

test = datasets.MNIST("data", train=False, download=True)
f = test.data[0].float() / 255
print(f.shape, f.unsqueeze(0).shape)
# @end

# @listing batch
batch = (test.data[:64].float() / 255).unsqueeze(1)
print(batch.shape)
photo = TF.to_tensor(image).unsqueeze(0)
print(photo.shape, photo.numel(), photo.nbytes)
# @end

assert photo.numel() == 3 * 448 * 448 == 602_112 and photo.nbytes == 2_408_448
assert torch.equal(batch[0, 0], f) and batch.nbytes == 200_704
assert 448 * 448 == 4 * 224 * 224

# @listing network
import sys

sys.path.append("chapters")  # the network's class is in chapters/cnn.py
from cnn import Net

model = Net()
model.load_state_dict(torch.load("weights/cnn.pt"))
model.eval()
with torch.no_grad():
    print(model.conv1(batch).shape)
    print(model(batch).shape)
    print(model(batch).argmax(dim=1)[:10])
print(test.targets[:10])
# @end

# Eight channels out of the first layer and sixteen out of the second; all 64 answers right.
assert model.conv1.out_channels == 8 and model.conv2.out_channels == 16
with torch.no_grad():
    assert (model(batch).argmax(dim=1) == test.targets[:64]).all()
    assert torch.equal(batch.view(64, 1, 28, 28)[0], test.data[0].float().view(1, 28, 28) / 255)
# A convolutional layer refuses the two-axis digit, and the photograph with channels last.
for bad in (f, torch.from_numpy(s).float().unsqueeze(0)):
    try:
        torch.nn.Conv2d(bad.shape[-1] if bad.ndim == 4 else 1, 8, kernel_size=3)(bad)
        refused = False
    except RuntimeError:
        refused = True
    assert refused

# ---- Change it and predict: the answers' listings ----

# @listing ans-shapes
print(t.permute(1, 2, 0).shape)
print(t[:, 30, 25].shape, t[1].shape, t[:, 15:21, 30:36].shape)
# @end

# @listing ans-means
print(t.mean(dim=(1, 2)))
# @end

# @listing ans-swap
swapped = t[[2, 1, 0]]
print(swapped[:, 30, 25])
no_red = t.clone()
no_red[0] = 0
print(no_red[:, 30, 25], no_red[:, 16, 32])
# @end

# @listing ans-batchmean
print(batch.mean(dim=(1, 2, 3)).shape)
print(batch.mean(dim=(0, 1)).shape)
# @end
