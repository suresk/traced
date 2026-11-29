"""Chapter 3: A weighted sum.

Run it from the code/ directory: python chapters/ch03.py
"""

# @listing flatten
import torch
from torchvision import datasets

test = datasets.MNIST("data", train=False, download=True)
f = test.data[0].float() / 255
v = f.flatten()
print(v.shape)
print(v[230], f[8, 6])
# @end

assert 28 * 8 + 6 == 230

# @listing weights
params = torch.load("weights/linear.pt")
W, b = params["weight"], params["bias"]
print(W.shape, b.shape)
# @end

# @listing six
w7 = W[7]
print(v[230:236])
print(w7[230:236])
print(v[230:236] * w7[230:236])
# @end

# @listing score
products = v * w7
print(products.shape)
print(products.sum())
print(products.sum() + b[7])
print(w7 @ v + b[7])
# @end

assert abs(products.sum().item() - 8.6738) < 2e-3 and abs(b[7].item() - 0.6156) < 2e-3
assert abs((products.sum() + b[7]).item() - 9.2894) < 2e-3
pos, neg = products[products > 0].sum().item(), products[products < 0].sum().item()
assert (products > 0).sum() == 95 and (products < 0).sum() == 21 and (products == 0).sum() == 668
assert abs(products[230:236].sum().item() - 1.0377) < 2e-3
assert abs(pos - 9.7159) < 2e-3 and abs(neg + 1.0421) < 2e-3, (pos, neg)

# @listing byrow
by_row = products.view(28, 28).sum(dim=1)
print(by_row[7:11].sum(), by_row[11:18].sum())
print(by_row[18:24].sum(), by_row[24:27].sum())
# @end

# The description of Figure 3.3: the top stroke, the upper downstroke, the lower downstroke
# (negative) and the foot (positive again).
assert abs(by_row[7:11].sum().item() - 5.9992) < 2e-3 and abs(by_row[11:18].sum().item() - 2.2972) < 2e-3
assert abs(by_row[18:24].sum().item() + 0.9176) < 2e-3 and abs(by_row[24:27].sum().item() - 1.2950) < 2e-3
assert by_row[:7].abs().sum() == 0 and by_row[27].abs() == 0

# @listing ten
scores = W @ v + b
print(scores.shape)
print(scores)
print(scores.argmax())
# @end

# Where the runner-up scores come from ("Ten scores at once"), by image row.
rows3, rows9, p1 = (v * W[3]).view(28, 28).sum(dim=1), (v * W[9]).view(28, 28).sum(dim=1), v * W[1]
assert abs(scores[3].item() - 3.6226) < 2e-3 and abs(scores[9].item() - 2.4707) < 2e-3
assert abs(rows3[7:11].sum().item() - 2.1443) < 2e-3 and abs(rows3[24:26].sum().item() - 1.5623) < 2e-3
assert abs(rows3[11:24].sum().item()) < 0.25  # the 3's middle rows add almost nothing
assert abs(rows9[7:11].sum().item() - 0.4523) < 2e-3 and abs(rows9[11:17].sum().item() - 3.0735) < 2e-3
assert abs(scores[1].item() + 7.1974) < 2e-3 and (p1 < 0).sum() == 93 and (v > 0).sum() == 116
assert abs(p1.view(28, 28)[7:10].sum().item() + 2.0951) < 2e-3 and abs(p1.sum().item() + 7.5627) < 2e-3

# How the rows of W relate to the mean images of Figure 1.5 (the test set's): loosely to the
# means themselves, closely to each mean minus the average of the ten.
_d = test.data.float() / 255
_means = torch.stack([_d[test.targets == k].mean(dim=0).flatten() for k in range(10)])
_cos = torch.nn.functional.cosine_similarity
_raw, _centered = _cos(W, _means, dim=1), _cos(W, _means - _means.mean(dim=0), dim=1)
assert 0.24 < _raw.min() and _raw.max() < 0.42, _raw
assert 0.60 < _centered.min() and _centered.max() < 0.77, _centered
_diff = _means - _means.mean(dim=0)
_clear = _diff.abs() > 0.1
assert abs(((W * _diff) > 0)[_clear].float().mean().item() - 0.886) < 5e-3
assert abs((W < 0).float().mean().item() - 0.5645) < 2e-3

# "What the weights reward": what lies under three regions of the weights for 7.
_m, _w7 = _means.view(10, 28, 28), W[7].view(28, 28)
assert divmod(_w7.argmin().item(), 28) == (13, 13) and divmod(_w7.argmax().item(), 28) == (10, 16)
assert abs(_w7.min().item() + 0.6092) < 2e-3 and abs(_w7.max().item() - 0.4215) < 2e-3
_center = _m[:, 12:15, 10:14].mean(dim=(1, 2))  # the blue patch left of center
assert _w7[12:15, 10:14].max() < 0 and _center[7] < 0.1 and _center[[3, 5, 8]].min() > 0.5
_above = _m[:, 4:6, 10:21].mean(dim=(1, 2))  # the blue band above the top stroke
assert _w7[4:6, 10:21].mean() < -0.1 and _above[7] < 0.01 and _above[2] > 0.4
_foot = _m[:, 24:26, 6:17].mean(dim=(1, 2))  # the red band along the bottom
assert _w7[24:26, 6:17].mean() > 0.1 and _foot.argmax() == 7

# @listing linear
from torch import nn

model = nn.Linear(784, 10)
model.load_state_dict(params)
with torch.no_grad():
    out = model(v)
print(out)
print(torch.allclose(out, scores, atol=1e-5))
print([p.shape for p in model.parameters()])
print(sum(p.numel() for p in model.parameters()))
# @end

assert 784 * 10 + 10 == 7850

# @listing accuracy
Xt = (test.data.float() / 255).flatten(start_dim=1)
with torch.no_grad():
    St = model(Xt)
print(Xt.shape, St.shape)
print(torch.allclose(St, Xt @ W.T + b, atol=1e-5))
correct = St.argmax(dim=1) == test.targets
print(correct.sum(), correct.float().mean())
# @end

assert correct.sum().item() == 9198
# "64 percent with averages for weights": Chapter 1's templates, the mean image of each digit,
# used as the ten rows of weights with no bias, are right on 6,374 of the 10,000.
assert ((Xt @ _means.T).argmax(dim=1) == test.targets).sum() == 6374

# The ninth test image: a 5 that scores highest as a 6 (7.22), with 5 third (2.36).
assert test.targets[8] == 5 and St[8].argsort(descending=True)[:3].tolist() == [6, 4, 5]
assert abs(St[8, 6].item() - 7.2186) < 2e-3 and abs(St[8, 5].item() - 2.3560) < 2e-3
assert (~correct).sum() == 802 and not correct[8] and correct[:8].all()

# @listing shift
print("shift  answer  score for 7    for  against")
with torch.no_grad():
    for shift in range(7):
        moved = torch.roll(f, shifts=shift, dims=1).flatten()
        s = model(moved)
        votes = moved * w7
        pro, con = votes[votes > 0].sum(), votes[votes < 0].sum()
        print(f"{shift:5}  {s.argmax():6}  {s[7]:11.2f}  {pro:5.2f}  {con:7.2f}")
# @end

# The ink is in columns 6 to 21, so a roll of up to 6 columns wraps only blank columns.
_ink = (f > 0).any(dim=0).nonzero().flatten()
assert _ink.min() == 6 and _ink.max() == 21 and f[:, :6].sum() == 0 and f[:, 22:].sum() == 0
for _shift in range(7):
    _padded = torch.zeros_like(f)
    _padded[:, _shift:] = f[:, : 28 - _shift]
    assert torch.equal(_padded, torch.roll(f, shifts=_shift, dims=1))
# Why the score falls, by stretch of the digit, at a shift of six columns: the top stroke
# (rows 7 to 10) and the upper downstroke (11 to 17) lose most of what they earned, and the
# lower downstroke (18 to 23) goes from -0.92 to -3.05.
_six = (torch.roll(f, shifts=6, dims=1) * w7.view(28, 28)).sum(dim=1)
assert abs(_six[7:11].sum().item() - 3.26) < 0.01 and abs(_six[11:18].sum().item() - 0.17) < 0.01
assert abs(_six[18:24].sum().item() + 3.05) < 0.01

# ---- Change it and predict: the answers' listings ----

# @listing ans-index
print(28 * 20 + 13, v[28 * 20 + 13], f[20, 13])
print(divmod(300, 28), f[10, 20], v[300])
# @end

# @listing ans-zeros
with torch.no_grad():
    print(model(torch.zeros(784)))
print(b)
# @end

assert b.argmax() == 5 and abs(b.max().item() - 1.1845) < 2e-3

# @listing ans-top
k = products.argmax()
print(k, divmod(k.item(), 28), v[k], w7[k], products[k])
k = products.argmin()
print(k, divmod(k.item(), 28), v[k], w7[k], products[k])
# @end

# @listing ans-shuffle
torch.manual_seed(0)
order = torch.randperm(784)
print(order[:6])
print((W @ v[order] + b).argmax(), W[7] @ v[order] + b[7])
print(W[7][order] @ v[order] + b[7])
Xs, Ws = Xt[:, order], W[:, order]
print(((Xs @ W.T + b).argmax(dim=1) == test.targets).sum())
print(((Xs @ Ws.T + b).argmax(dim=1) == test.targets).sum())
# @end

assert abs(products.max().item() / scores[7].item()) < 0.04
