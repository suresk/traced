"""Chapter 4: Scores into probabilities.

Run it from the code/ directory: python chapters/ch04.py
"""

# @listing scores
import torch
from torch import nn
from torchvision import datasets

test = datasets.MNIST("data", train=False, download=True)
Xt = (test.data.float() / 255).flatten(start_dim=1)
model = nn.Linear(784, 10)
model.load_state_dict(torch.load("weights/linear.pt"))
with torch.no_grad():
    St = model(Xt)
torch.set_printoptions(sci_mode=False)
s = St[0]
print(s)
# @end

# @listing exp
e = torch.exp(s)
print(e)
print(e.sum())
# @end

# @listing normalize
p = e / e.sum()
print(p)
print(p.sum(), p.argmax())
# @end

import math

assert abs(math.exp(9.2894) - 10823.0) < 15 and abs(e.sum().item() - 10877.04) < 1
assert abs(p[7].item() - 0.9949) < 2e-4 and abs(p[3].item() - 0.0034) < 2e-4
assert abs(e[3].item() - 37.43) < 0.05 and abs(e[1].item() - 0.0007) < 1e-4
# Squaring would not keep the order: class 1's -7.20 would outrank class 3's 3.62.
assert abs((s[1] ** 2).item() - 51.80) < 0.05 and abs((s[3] ** 2).item() - 13.12) < 0.05
# No probability is zero, whatever four decimals show.
assert p.min() > 0 and p.min() < 1e-7

# @listing softmax
print(torch.softmax(s, dim=0))
# @end

assert torch.allclose(torch.softmax(s, dim=0), p, atol=1e-6)

# @listing batch
Pt = torch.softmax(St, dim=1)
print(Pt.shape)
print(Pt[:3].sum(dim=1))
print(Pt[8])
# @end

assert test.targets[8] == 5 and abs(Pt[8, 6].item() - 0.9721) < 2e-4 and abs(Pt[8, 5].item() - 0.0075) < 2e-4

# @listing right
n = torch.arange(len(Pt))
right = Pt[n, test.targets]
print(right.shape)
print(right[:10])
# @end

assert (right[:10] > 0.9).sum() == 9 and right[8] < 0.01

# @listing summary
conf = Pt.max(dim=1).values
correct = Pt.argmax(dim=1) == test.targets
print(right.mean())
print(conf[correct].mean(), conf[~correct].mean())
print((right < 0.01).sum())
# @end

assert correct.sum() == 9198

# @listing calibration
sure = conf > 0.9
print(sure.sum(), (sure & correct).sum())
print(conf[sure].mean(), correct[sure].float().mean())
print(conf.mean(), correct.float().mean())
# @end

assert sure.sum() == 6608 and (sure & correct).sum() == 6554 and abs(6554 / 6608 - 0.992) < 5e-4
assert abs(conf[sure].mean().item() - 0.9727) < 5e-4 and abs(conf.mean().item() - 0.8810) < 5e-4

# @listing ratio
print(s[7] - s[3])
print(p[7] / p[3], torch.exp(s[7] - s[3]))
# @end

assert abs((s[7] - s[3]).item() - 5.6668) < 2e-3
assert abs(math.exp(5.6668) - 289.11) < 0.05 and abs(math.exp(1) - 2.718) < 1e-3

# @listing shift
print(torch.softmax(s + 100, dim=0)[7], torch.softmax(s - 9.2894, dim=0)[7])
# @end

# The two-class curve of Figure 4.3.
assert abs(torch.sigmoid(torch.tensor(5.6668)).item() - 0.9966) < 1e-4
assert abs(torch.sigmoid(torch.tensor(2.0)).item() - 0.8808) < 1e-4

# @listing temperature
print("    T    p[7]    p[3]      p[1]")
for T in (0.5, 1.0, 2.0, 5.0, 100.0):
    q = torch.softmax(s / T, dim=0)
    print(f"{T:5}  {q[7]:.4f}  {q[3]:.4f}  {q[1]:.6f}")
# @end

# Halving T squares each ratio: 289 becomes about 83,600. A base other than e is a
# temperature: 2 ** s is exp(s * ln 2), a temperature of 1 / ln 2, about 1.44.
_half = torch.softmax(s / 0.5, dim=0)
assert abs((_half[7] / _half[3]).item() / 289.1152**2 - 1) < 1e-3 and abs(289.1152**2 - 83588) < 5
assert torch.allclose(2.0**s / (2.0**s).sum(), torch.softmax(s * math.log(2), dim=0), atol=1e-6)
assert abs(1 / math.log(2) - 1.44) < 5e-3
_hot = torch.softmax(s / 100, dim=0)
assert 0.09 < _hot.min() and _hot.max() < 0.11

# @listing overflow
big = torch.tensor([1000.0, 999.0, 990.0])
print(torch.exp(big))
print(torch.exp(big) / torch.exp(big).sum())
print(torch.softmax(big, dim=0))
print(torch.exp(big - big.max()))
# @end

assert torch.isinf(torch.exp(torch.tensor(89.0))) and torch.isfinite(torch.exp(torch.tensor(88.0)))

# The close of Part I quotes Part II's network: 98.36 percent with 5,258 parameters.
import sys
sys.path.append("chapters")  # the book's own modules are in chapters/
from cnn import Net

_cnn = Net()
_cnn.load_state_dict(torch.load("weights/cnn.pt"))
with torch.no_grad():
    _hits = (_cnn(Xt.view(-1, 1, 28, 28)).argmax(dim=1) == test.targets).sum()
assert _hits == 9836 and sum(w.numel() for w in _cnn.parameters()) == 5258
assert sum(w.numel() for w in model.parameters()) == 7850

# ---- Change it and predict: the answers' listings ----

# @listing ans-uniform
print(torch.softmax(torch.zeros(4), dim=0))
print(torch.softmax(torch.tensor([3.0, 3.0, 3.0, 3.0]), dim=0))
print(torch.softmax(torch.tensor([2.0, 0.0]), dim=0), 1 / (1 + math.exp(-2.0)))
# @end

# @listing ans-argmax
print(torch.equal(Pt.argmax(dim=1), St.argmax(dim=1)))
# @end

# @listing ans-double
print(torch.softmax(2 * s, dim=0)[7], torch.softmax(2 * St[8], dim=0)[6])
print(torch.softmax(2 * St, dim=1)[n, test.targets].mean())
# @end

# Chapter 11's measure, the mean of -log(probability of the right class), gets worse
# when the logits are doubled, although the mean probability gets better.
_loss = -torch.log(right).mean().item()
_loss2 = -torch.log(torch.softmax(2 * St, dim=1)[n, test.targets]).mean().item()
assert abs(_loss - 0.2876) < 1e-3 and abs(_loss2 - 0.3338) < 1e-3

# @listing ans-dim
wrong_axis = torch.softmax(St, dim=0)
print(wrong_axis.shape, wrong_axis[0].sum(), wrong_axis[:, 0].sum())
# @end
