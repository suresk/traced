"""Chapter 1: A picture is a grid of numbers.

Run it from the code/ directory: python chapters/ch01.py
"""

# @listing load
from torchvision import datasets

test = datasets.MNIST("data", train=False, download=True)
image, label = test[0]
print(image.size, image.mode, label)
# @end

# @listing preview
import sys

import torch

sys.path.append("chapters")  # the network's class is in chapters/cnn.py
from cnn import Net

torch.set_printoptions(sci_mode=False)
model = Net()
model.load_state_dict(torch.load("weights/cnn.pt"))
model.eval()
pixels = test.data[0].float().view(1, 1, 28, 28) / 255
with torch.no_grad():
    probs = torch.softmax(model(pixels), dim=1)
print(probs)
print(probs.argmax().item(), probs.max())
# @end

# What the prose says about the preview and about the network's size.
assert probs.argmax().item() == 7 == label and abs(probs.max().item() - 0.9999) < 1e-4
assert probs[0].topk(2).indices.tolist() == [7, 9]
assert sum(p.numel() for p in model.parameters()) == 5258
assert sum(p.numel() for p in model.parameters() if p.ndim > 1) == 5224  # weights; 34 biases
# Multiplications in one forward pass: each output value of a convolution is 9 products per
# input channel, and the last layer is 400 products per class. "About 190,000."
assert 8 * 9 * 26 * 26 + 16 * 8 * 9 * 11 * 11 + 10 * 400 == 192_064

# @listing tensor
x = test.data[0]
print(x.shape, x.dtype)
# @end

# "x[7] is the 28 numbers of row 7 of the figure": one index selects a whole row.
assert x[7].shape == (28,) and x[7, 6:12].tolist() == [84, 185, 159, 151, 60, 36]

# @listing pixel
print(x[8, 6])
print(x[8, 6].item())
# @end

# @listing patch
patch = x[7:10, 6:12]
print(patch)
print(patch.shape)
# @end

# @listing count
print(x.min().item(), x.max().item())
print((x == 0).sum().item(), (x > 0).sum().item())
# @end

assert x.numel() == 784 and (x == 0).sum() == 668 and (x > 0).sum() == 116

# @listing wrap
a = torch.tensor(200, dtype=torch.uint8)
b = torch.tensor(100, dtype=torch.uint8)
print(a + b)
# @end

# "Hand x to the network and it raises an error": a layer refuses uint8 input.
try:
    model(x.view(1, 1, 28, 28))
    refused = False
except RuntimeError:
    refused = True
assert refused

# @listing float
f = x.float() / 255
print(f.dtype)
print(f[8, 6])
print(f[7:10, 6:12])
# @end

assert abs(f[8, 6].item() - 222 / 255) < 1e-7 and abs(222 / 255 - 0.8706) < 5e-5
# f holds the numbers the preview handed to the network.
assert torch.equal(pixels[0, 0], f)

# One byte per pixel as uint8 and four as float32: 784 bytes against 3,136.
assert (x.element_size(), x.nbytes, f.element_size(), f.nbytes) == (1, 784, 4, 3136)

# @listing sum
print(f.sum())
print(f.mean())
# @end

assert abs(f.sum().item() - 72.3686) < 1e-3 and abs(f.mean().item() - 0.0923) < 1e-4
assert abs(72.3686 / 784 - 0.0923) < 1e-4

# @listing rows
rows = f.sum(dim=1)
print(rows.shape)
print(rows[6:12])
# @end

assert rows.argmax().item() == 8 and abs(rows[8].item() - 12.8824) < 1e-3
assert abs((84 + 185 + 159 + 151 + 60 + 36) / 255 - rows[7].item()) < 1e-4
# Figure 1.3's row totals: two long bars (rows 8 and 9, 16 inked pixels each), then a tail of
# small, similar totals where the diagonal crosses each row (3 to 5 inked pixels).
assert rows[8] > 12 and rows[9] > 12 and rows[10] < 4
assert ((f[8] > 0).sum(), (f[9] > 0).sum()) == (16, 16)
assert rows[11:27].min() > 2.0 and rows[11:27].max() < 3.5
assert (f[11:27] > 0).sum(dim=1).min() == 3 and (f[11:27] > 0).sum(dim=1).max() == 5

# @listing cols
cols = f.sum(dim=0)
print(cols[6:12])
print(cols.argmax(), cols.max())
# @end

# Figure 1.3's column totals: a low shoulder (columns 6 to 9, inked only in rows 7 to 9, the
# top stroke) and then a broad hump (columns 11 to 19).
assert cols[6:10].min() > 1.4 and cols[6:10].max() < 2.2
assert cols[11:20].min() > 5.6 and cols[11:20].max() < 7.5
assert (f[:, 6:10] > 0).nonzero()[:, 0].min() == 7 and (f[:, 6:10] > 0).nonzero()[:, 0].max() == 9
# Column 13: the top stroke crosses it (rows 8 and 9) and the diagonal runs down it (19 to 26).
assert f[8:10, 13].min() > 0.7 and (f[19:27, 13] > 0).all() and (f[11:19, 13] == 0).all()

# @listing draw
import matplotlib.pyplot as plt

canvas = torch.zeros(28, 28)
canvas[4:24, 13:15] = 1.0
canvas[13:15, 4:24] = 0.5
plt.imshow(canvas, cmap="gray", vmin=0, vmax=1)
plt.savefig("plus.png")
# @end

plt.close()
import os

os.remove("plus.png")
# The horizontal bar is drawn second, so the 4 pixels where the bars cross end at 0.5:
# 36 pixels at 1.0 and 40 at 0.5.
assert canvas.sum().item() == 36 * 1.0 + 40 * 0.5 == 56

# @listing plus
with torch.no_grad():
    print(torch.softmax(model(canvas.view(1, 1, 28, 28)), dim=1))
# @end

with torch.no_grad():
    _p = torch.softmax(model(canvas.view(1, 1, 28, 28)), dim=1)[0]
assert abs(_p[1].item() - 0.5889) < 2e-3 and abs(_p[4].item() - 0.4086) < 2e-3

# @listing all
print(test.data.shape, test.data.dtype)
print(test.targets[:10])
# @end

# @listing sevens
sevens = test.data[test.targets == 7]
print(sevens.shape)
mean7 = (sevens.float() / 255).mean(dim=0)
print(mean7.shape, mean7.max())
# @end

assert test.data.nbytes == 7_840_000 and len(sevens) == 1028
assert test.data[0, 8, 6] == 222
# "No pixel is inked in every 7" (the most widely shared pixel is inked in 93 percent of them).
assert not (sevens > 0).all(dim=0).any() and abs(mean7.max().item() - 0.7724) < 1e-3

# @listing overlap
d = test.data.float() / 255
means = torch.stack([d[test.targets == k].mean(dim=0) for k in range(10)])
print(means.shape)
print((means * f).sum(dim=(1, 2)))
# @end

_o = (means * f).sum(dim=(1, 2))
assert _o.argsort(descending=True)[:3].tolist() == [7, 9, 8] and _o.argmin().item() == 1
assert torch.equal(means[7], mean7)
# "Scored this way, 64 percent of the test digits land on their own template" (6,374), and
# templates averaged from the training images instead give 63 percent (6,310).
_flat = d.flatten(start_dim=1)
assert ((_flat @ means.flatten(start_dim=1).T).argmax(dim=1) == test.targets).sum() == 6374
_train = datasets.MNIST("data", train=True, download=True)
_tm = torch.stack([(_train.data[_train.targets == k].float() / 255).mean(dim=0) for k in range(10)])
assert ((_flat @ _tm.flatten(start_dim=1).T).argmax(dim=1) == test.targets).sum() == 6310
# The network of the preview gets 98.36 percent, and Chapter 3's classifier 91.98 percent.
with torch.no_grad():
    assert (model(d.unsqueeze(1)).argmax(dim=1) == test.targets).sum() == 9836
_lin = torch.load("weights/linear.pt")
assert ((_flat @ _lin["weight"].T + _lin["bias"]).argmax(dim=1) == test.targets).sum() == 9198
# "More than half of those weights are negative." (Chapter 3 says what they resemble: each
# mean image with the average of all ten subtracted. The cosine similarity of each row of W
# with its centered template is 0.61 to 0.76, against 0.25 to 0.41 with the template itself.)
_t = means.flatten(start_dim=1)
_raw = torch.cosine_similarity(_lin["weight"], _t)
_cen = torch.cosine_similarity(_lin["weight"], _t - _t.mean(dim=0))
assert _cen.min() > 0.6 and _raw.max() < 0.42 and (_lin["weight"] < 0).float().mean() > 0.5

# ---- Change it and predict: the answers' listings ----

# @listing ans-index
print(x[10, 19].item(), x[10][19].item(), x[19, 10].item())
# @end

# @listing ans-axes
d = test.data.float() / 255
print(d.mean(dim=0).shape)
print(d.mean(dim=(1, 2)).shape)
print(d.mean().shape, d.mean())
# @end

# @listing ans-invert
print((255 - x)[8, 6], (1 - f)[8, 6])
print((-x)[8, 6])
with torch.no_grad():
    print(torch.softmax(model((1 - f).view(1, 1, 28, 28)), dim=1))
# @end

# The network on the negative of every test digit: 4,020 of 10,000 right.
with torch.no_grad():
    assert (model((1 - d).unsqueeze(1)).argmax(dim=1) == test.targets).sum() == 4020
    _n = torch.softmax(model((1 - f).view(1, 1, 28, 28)), dim=1)[0]
assert _n.argmax().item() == 8 and abs(_n[8].item() - 0.4810) < 2e-3

# @listing ans-ink
ink = torch.stack([d[test.targets == k].mean() for k in range(10)])
print(ink)
print(ink.argmin(), ink.argmax())
# @end

assert ink.argsort().tolist()[:2] == [1, 7]  # the 1 has the least ink, then the 7
