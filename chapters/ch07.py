"""Chapter 7: Many filters, many channels.

Run it from the code/ directory: python chapters/ch07.py
"""

# @listing setup
import torch
import torch.nn.functional as F
from torch import nn
from torchvision import datasets

torch.set_printoptions(sci_mode=False)
test = datasets.MNIST("data", train=False, download=True)
f = test.data[0].float() / 255
x = f.view(1, 1, 28, 28)
params = torch.load("weights/cnn.pt")
W1, b1 = params["conv1.weight"], params["conv1.bias"]
print(W1.shape, b1.shape)
# @end

# @listing filters
print(W1[7, 0])
print(W1[6, 0])
print(b1)
# @end

# @listing eight
a1 = F.conv2d(x, W1, b1)
print(a1.shape)
print(a1[0, 2, 8, 7], a1[0, 7, 8, 7], a1[0, 6, 8, 7])
# @end

assert abs(a1[0, 2, 8, 7].item() - 2.1595) < 2e-3

# @listing column
print(a1[0, :, 8, 7])
print(a1[0, :, 2, 2])
# @end

assert torch.allclose(a1[0, :, 2, 2], b1, atol=1e-6)

# Facts the text states about the eight filters.
sums = W1.sum(dim=(1, 2, 3))
assert abs(sums[6].item() - 6.111) < 5e-3 and abs(sums[5].item() - 4.143) < 5e-3 and abs(sums[3].item() + 1.260) < 5e-3
assert abs(b1[3].item() - 0.6698) < 5e-4 and abs(a1[0, 6].max().item() - 5.858) < 5e-3
assert abs(a1[0, 7].max().item() - 2.013) < 5e-3 and divmod(a1[0, 7].argmax().item(), 26) == (7, 14)
assert abs(a1[0, 3].min().item() + 0.672) < 5e-3
assert abs(a1[0, 5].max().item() - 3.983) < 5e-3  # Figure 7.2's caption
assert (W1[6] < 0).sum() == 0 and W1[6, 0, :, :2].sum() > 0.85 * sums[6]
assert W1[5, 0, 1:, 1:].sum() > 0.85 * sums[5] and abs(b1[7].item() - 0.2733) < 5e-4
assert (W1[7, 0, 0] < 0).all() and (W1[7, 0, 2] > 0).all()
assert a1[0, [0, 1, 4]].abs().max() < 1.05  # filters 0, 1 and 4 stay within about 1
# Filter 7 is close to filter 2 with its signs reversed; 0 and 1 are fainter relatives.
_flat = W1.view(8, 9)
_cos = F.cosine_similarity(_flat[:, None, :], _flat[None, :, :], dim=2)
assert _cos[2, 7] < -0.95 and _cos[0, 7] > 0.75 and _cos[1, 2] > 0.75
assert (W1[0, 0, 0] < 0).all() and (W1[0, 0, 2] > 0).all() and (W1[1, 0, 0] > 0).all()

# @listing layer
conv1 = nn.Conv2d(in_channels=1, out_channels=8, kernel_size=3)
print(conv1.weight.shape, conv1.bias.shape)
conv1.load_state_dict({"weight": W1, "bias": b1})
print(conv1)
with torch.no_grad():
    print(torch.equal(conv1(x), a1))
    print(conv1(torch.zeros(1, 1, 100, 60)).shape)
print(sum(p.numel() for p in conv1.parameters()))
# @end

# @listing color
from PIL import Image
from torchvision.transforms import functional as TF

small = Image.open("images/strawberries.jpg").resize((56, 56), Image.BOX)
t = TF.to_tensor(small).unsqueeze(0)
kc = torch.zeros(1, 3, 3, 3)
kc[0, 0] = 1 / 9
kc[0, 1] = -1 / 9
m = F.conv2d(t, kc)
print(t.shape, kc.shape, m.shape)
print(m[0, 0, 29, 24], m[0, 0, 15, 31])
# @end

assert abs(m[0, 0, 29, 24].item() - 0.7904) < 3e-3 and abs(m[0, 0, 15, 31].item() - 0.0105) < 3e-3

# @listing second-input
h1 = F.max_pool2d(F.relu(a1), 2)
print(h1.shape)
W2, b2 = params["conv2.weight"], params["conv2.bias"]
print(W2.shape, b2.shape)
# @end

# @listing block
window = h1[0, :, 3:6, 3:6]
print(window.shape, W2[2].shape)
parts = (window * W2[2]).sum(dim=(1, 2))
print(parts)
print(parts.sum() + b2[2])
# @end

assert abs((parts.sum() + b2[2]).item() - 7.6083) < 3e-3 and abs(b2[2].item() + 0.0181) < 5e-4
assert abs(parts[6].item() - 2.2948) < 3e-3 and abs(parts[2].item() - 1.9627) < 3e-3
assert abs(parts.sum().item() - 7.6263) < 3e-4  # the eight partial sums, before the bias
assert parts[[2, 5, 6, 7]].sum() > 0.95 * parts.sum()  # four channels supply nearly all of it
# Channels 3 and 4 add almost nothing, and not because their weights are small: channel 3's
# slice is larger in total than channel 0's or channel 1's. Its products cancel, about -0.05
# from the middle row of the window against +0.05 from the bottom row.
_size = W2[2].abs().sum(dim=(1, 2))
assert _size[3] > _size[0] > _size[1] and parts[3].abs() < 0.03 and parts[4].abs() < 0.03
_rows3 = (window[3] * W2[2, 3]).sum(dim=1)
assert abs(_rows3[1].item() + 0.050) < 3e-3 and abs(_rows3[2].item() - 0.046) < 3e-3
_rows4 = (window[4] * W2[2, 4]).sum(dim=1)
assert (window[3, 1:] > 0.58).all() and (window[3, 1:] < 0.68).all() and (window[7, 0] > 1.8).all()
assert _rows4[0] < 0 < _rows4[2] and (W2[2, 4] > 0).sum() == 4 and (W2[2, 3] > 0).sum() == 4
# The other slices: the ink channels 5 and 6 have negative bottom rows, channel 5 a positive
# top row, and channel 7 (upper edges) a positive top row.
assert (W2[2, 5, 0] > 0).all() and (W2[2, 5, 2] < 0).all() and (W2[2, 6, 2] < 0).all()
assert (W2[2, 7, 0] > 0).all() and (window[5:7, 2] < 0.35).all() and (window[5:7, 0] > 3).all()

# @listing window-two
print(window[2])
print(W2[2, 2])
# @end

# The channel 2 slice has five positive weights, and its three largest are its middle row.
assert (W2[2, 2] > 0).sum() == 5 and W2[2, 2, 1].min() > W2[2, 2, [0, 2]].max()
assert abs(window[2, 1, 0].item() - 2.1595) < 2e-3 and h1[0, 2, 4, 3] == window[2, 1, 0]

# @listing second
a2 = F.conv2d(h1, W2, b2)
print(a2.shape)
print(a2[0, 2, 3, 3], a2.max())
# @end

assert a2.argmax().item() == 2 * 121 + 3 * 11 + 3  # filter 2, row 3, column 3 is the largest of all

# @listing count
conv2 = nn.Conv2d(8, 16, kernel_size=3)
print(sum(p.numel() for p in conv1.parameters()))
print(sum(p.numel() for p in conv2.parameters()))
print(8 * 13 * 13, 16 * 11 * 11, 8 * 13 * 13 * 16 * 11 * 11)
# @end

assert 8 * 1 * 9 + 8 == 80 and 16 * 8 * 9 + 16 == 1168 and 1352 * 1936 == 2_617_472
assert 2000 < 2_617_472 / 1168 < 2500 and 8 * 3 * 3 == 72 and 8 * 26 * 26 == 5408

# ---- Change it and predict: the answers' listings ----

# @listing ans-count
big = nn.Conv2d(3, 64, kernel_size=7, stride=2, padding=3, bias=False)
print(big.weight.shape, big.weight.numel())
# @end

assert 3 * 7 * 7 == 147 and 147 > 80

# @listing ans-one
w = torch.tensor([0.299, 0.587, 0.114])
gray_conv = F.conv2d(t, w.view(1, 3, 1, 1))
gray_sum = (w.view(3, 1, 1) * t[0]).sum(dim=0)
print(gray_conv.shape)
print(torch.allclose(gray_conv[0, 0], gray_sum, atol=1e-6))
# @end

# @listing ans-swap
order = [1, 0, 2, 3, 4, 5, 6, 7]
swapped = F.conv2d(x, W1[order], b1[order])
print(torch.equal(swapped[0, 0], a1[0, 1]), torch.equal(swapped[0, 1], a1[0, 0]))
print(torch.equal(swapped[0, 2:], a1[0, 2:]))
# @end
