"""Chapter 6: Sliding the filter.

Run it from the code/ directory: python chapters/ch06.py
"""

# @listing setup
import torch
import torch.nn.functional as F
from torchvision import datasets

torch.set_printoptions(sci_mode=False)
test = datasets.MNIST("data", train=False, download=True)
f = test.data[0].float() / 255
k = torch.tensor([[1.0, 1.0, 1.0],
                  [0.0, 0.0, 0.0],
                  [-1.0, -1.0, -1.0]])
# @end

# @listing loop
out = torch.zeros(26, 26)
for i in range(26):
    for j in range(26):
        out[i, j] = (f[i:i + 3, j:j + 3] * k).sum()
print(out.shape)
print(out[8, 7], out[6, 7])
# @end

# @listing region
print(out[5:11, 5:10])
# @end

assert (out.abs() < 1e-6).sum() == 475 and (out > 0.5).sum() == 73 and (out < -0.5).sum() == 71
assert abs(out[8, 9].item() - 2.8706) < 1e-4 and abs(out[7, 7].item() - 0.7647) < 1e-4
# The 475 zero cells are the windows that hold nothing but background.
_ink = torch.stack([torch.stack([f[i:i + 3, j:j + 3].sum() for j in range(26)]) for i in range(26)])
assert torch.equal(out.abs() < 1e-6, _ink == 0)
assert abs(out.max().item() - 2.9882) < 1e-4 and abs(out.min().item() + 2.9882) < 1e-4
# The foot of the 7: ink in rows 25 and 26 above the blank row 27, and a strong positive
# response there in the map's last row.
assert f[26].sum() > 0 and f[27].sum() == 0 and abs(out[25, 11].item() - 2.8510) < 1e-4

# @listing conv
x = f.view(1, 1, 28, 28)
w = k.view(1, 1, 3, 3)
y = F.conv2d(x, w)
print(y.shape)
print(torch.allclose(y[0, 0], out, atol=1e-6))
# @end

# @listing learned
params = torch.load("weights/cnn.pt")
w2 = params["conv1.weight"][2:3]
b2 = params["conv1.bias"][2:3]
print(w2.shape, b2.shape)
y2 = F.conv2d(x, w2, b2)
print(y2.shape, y2[0, 0, 8, 7], y2[0, 0, 2, 2])
print(y2.max(), divmod(y2.argmax().item(), 26))
# @end

assert abs(y2.max().item() - 2.1954) < 2e-3 and divmod(y2.argmax().item(), 26) == (25, 11)
# "About 70 percent the size", wherever the hand-made filter responds strongly.
_strong = y[0, 0].abs() > 1
assert abs((y2[0, 0][_strong] / y[0, 0][_strong]).median().item() - 0.71) < 0.01
assert torch.corrcoef(torch.stack([y.flatten(), y2.flatten()]))[0, 1] > 0.99

# @listing shift
print(f[:, 26:].sum())
moved = torch.roll(f, shifts=2, dims=1)
xm = moved.view(1, 1, 28, 28)
ym = F.conv2d(xm, w)
print(torch.allclose(ym[0, 0], torch.roll(y[0, 0], shifts=2, dims=1), atol=1e-6))
print(ym[0, 0, 8, 9], y[0, 0, 8, 7])
ym2 = F.conv2d(xm, w2, b2)
print(torch.allclose(ym2[0, 0], torch.roll(y2[0, 0], shifts=2, dims=1), atol=1e-6))
# @end

# Nothing wraps around when the digit is rolled two columns: its ink is in columns 6 to 21.
assert f[:, -2:].sum() == 0 and f[:, :6].sum() == 0 and f[:, 22:].sum() == 0
# Chapter 3's numbers for the linear classifier: the score for 7 at shifts of 0 and 4.
_lin = torch.load("weights/linear.pt")
_s0 = _lin["weight"] @ f.flatten() + _lin["bias"]
_s4 = _lin["weight"] @ torch.roll(f, shifts=4, dims=1).flatten() + _lin["bias"]
assert abs(_s0[7].item() - 9.29) < 0.01 and abs(_s4[7].item() - 4.78) < 0.01

# @listing sizes
print(F.conv2d(x, torch.ones(1, 1, 5, 5)).shape)
print(F.conv2d(x, torch.ones(1, 1, 28, 28)).shape)
# @end

# The sizes on the way to Chapter 10's linear layer: 28, 26, 13, 11, 5, and 16 channels of 5 x 5.
assert 28 - 3 + 1 == 26 and 26 // 2 == 13 and 13 - 3 + 1 == 11 and 11 // 2 == 5 and 16 * 5 * 5 == 400
# 1,134 of the 10,000 test digits have ink in the last two rows or columns.
_all = test.data.float()
assert ((_all[:, 26:, :].sum(dim=(1, 2)) + _all[:, :, 26:].sum(dim=(1, 2))) > 0).sum() == 1134

# @listing padding
yp = F.conv2d(x, w, padding=1)
print(yp.shape)
print(torch.allclose(yp[0, 0, 1:-1, 1:-1], y[0, 0], atol=1e-6))
print(torch.allclose(F.conv2d(x, w, padding="same"), yp, atol=1e-6))
# @end

# @listing stride
ys = F.conv2d(x, w, stride=2)
print(ys.shape)
print(torch.allclose(ys[0, 0], y[0, 0, ::2, ::2], atol=1e-6))
# @end

# With a stride of 2 the last window starts at column 24 and ends at column 26.
assert (28 - 3) // 2 == 12 and 2 * 12 + 2 == 26 and 169 * 4 == 676

# ---- Change it and predict: the answers' listings ----

# @listing ans-sizes
print(F.conv2d(x, w, stride=3).shape)
print(F.conv2d(x, w, stride=2, padding=1).shape)
photo = torch.zeros(1, 3, 224, 224)
print(F.conv2d(photo, torch.zeros(64, 3, 7, 7), stride=2, padding=3).shape)
# @end

assert (28 - 3) // 3 + 1 == 9 and (28 + 2 - 3) // 2 + 1 == 14 and (224 + 6 - 7) // 2 + 1 == 112
assert 3 * 8 + 2 == 26  # with a stride of 3 the last window also ends at column 26

# @listing ans-cover
count = torch.zeros(28, 28)
for i in range(26):
    for j in range(26):
        count[i:i + 3, j:j + 3] += 1
print(count[0, :4])
print(count[1, :4])
print(count[14, 14], count.sum())
cover = F.conv2d(torch.ones(1, 1, 26, 26), torch.ones(1, 1, 3, 3), padding=2)
print(torch.equal(cover[0, 0], count))
# @end

assert count.sum().item() == 676 * 9 and (count[2:26, 2:26] == 9).all()

# @listing ans-blur
blur = F.conv2d(x, torch.full((1, 1, 3, 3), 1 / 9))
print(blur.max(), f.max())
print(blur.sum(), f.sum())
# @end

# The blur loses a third of the ink in row 26, whose pixels are in 6 windows, not 9.
assert abs((f.sum() - blur.sum()).item() - f[26].sum().item() / 3) < 1e-4 and count[26, 11] == 6

# @listing ans-stride-shift
one = torch.roll(f, shifts=1, dims=1).view(1, 1, 28, 28)
ys1 = F.conv2d(one, w, stride=2)[0, 0]
ys2 = F.conv2d(xm, w, stride=2)[0, 0]
print(torch.allclose(ys2, torch.roll(ys[0, 0], shifts=1, dims=1), atol=1e-6))
print([torch.allclose(ys1, torch.roll(ys[0, 0], shifts=s, dims=1), atol=1e-6)
       for s in (0, 1)])
print(torch.allclose(ys1[:, 1:], y[0, 0, ::2, 1:24:2], atol=1e-6))
# @end
