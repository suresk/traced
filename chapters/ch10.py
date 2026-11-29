"""Chapter 10: The whole forward pass.

Run it from the code/ directory: python chapters/ch10.py
"""

# @listing load
import torch
import torch.nn.functional as F
from torch import nn
from torchvision import datasets

import sys
sys.path.append("chapters")  # the book's own modules are in chapters/
from cnn import Net

torch.set_printoptions(sci_mode=False)
model = Net()
model.load_state_dict(torch.load("weights/cnn.pt"))
model.eval()
print(model)
# @end

# @listing one
test = datasets.MNIST("data", train=False, download=True)
f = test.data[0].float() / 255
x = f.view(1, 1, 28, 28)
with torch.no_grad():
    logits = model(x)
print(logits.shape)
print(logits)
print(torch.softmax(logits, dim=1)[0, 7], logits.argmax(dim=1))
# @end

assert abs(logits[0, 7].item() - 15.4838) < 5e-3 and abs(torch.softmax(logits, dim=1)[0, 7].item() - 0.9999) < 1e-4

# @listing steps
with torch.no_grad():
    a1 = model.conv1(x)
    h1 = F.max_pool2d(F.relu(a1), 2)
    a2 = model.conv2(h1)
    h2 = F.max_pool2d(F.relu(a2), 2)
    v = h2.flatten(start_dim=1)
    out = model.fc(v)
steps = {"x": x, "a1": a1, "h1": h1, "a2": a2, "h2": h2, "v": v, "out": out}
for name, t in steps.items():
    print(f"{name:4}{str(tuple(t.shape)):18}{t.numel():6}")
print(torch.equal(out, logits))
# @end

assert abs(a1[0, 2, 8, 7].item() - 2.1595) < 2e-3 and abs(h1[0, 2, 4, 3].item() - 2.1595) < 2e-3
assert abs(a2[0, 2, 3, 3].item() - 7.6083) < 3e-3 and abs(h2[0, 2, 1, 1].item() - 7.6083) < 3e-3

# @listing flat
print(v[0, 25 * 2 + 5 * 1 + 1], h2[0, 2, 1, 1])
print((v > 0).sum())
# @end

assert (v > 0).sum() == 218

# @listing seven
w7 = model.fc.weight[7].detach()
products = w7 * v[0]
print(products.sum() + model.fc.bias[7].detach())
by_channel = products.view(16, 5, 5).sum(dim=(1, 2))
print(by_channel)
# @end

assert h2[0, 3].sum() == 0 and by_channel.argmax() == 2
assert abs(by_channel[2].item() - 4.3623) < 5e-3 and abs(by_channel[7].item() - 3.1489) < 5e-3
assert abs(by_channel[9].item() + 1.5530) < 5e-3 and abs(model.fc.bias[7].item() - 0.0409) < 5e-4

# @listing top
k = products.argmax().item()
print(k, (k // 25, k % 25 // 5, k % 5))
print(v[0, k], w7[k], products[k])
# @end

assert (k // 25, k % 25 // 5, k % 5) == (2, 1, 2) and abs(products[k].item() - 1.9296) < 3e-3

# @listing count
for name, p in model.named_parameters():
    print(f"{name:14}{str(tuple(p.shape)):16}{p.numel():6}")
print(sum(p.numel() for p in model.parameters()))
# @end

assert 80 + 1168 + 4010 == 5258 and 26 * 26 * 8 * 9 == 48_672 and 11 * 11 * 16 * 72 == 139_392
assert 48_672 + 139_392 + 4000 == 192_064

# @listing accuracy
Xt = (test.data.float() / 255).unsqueeze(1)
with torch.no_grad():
    Lt = model(Xt)
pred = Lt.argmax(dim=1)
correct = pred == test.targets
print(Lt.shape, correct.sum())
right = torch.softmax(Lt, dim=1)[torch.arange(10000), test.targets]
print(right.mean())
# @end

assert correct.sum() == 9836 and abs(right.mean().item() - 0.9740) < 1e-3

# @listing compare
linear = nn.Linear(784, 10)
linear.load_state_dict(torch.load("weights/linear.pt"))
with torch.no_grad():
    linear_correct = linear(Xt.flatten(start_dim=1)).argmax(dim=1) == test.targets
print((~linear_correct).sum(), (~linear_correct & correct).sum())
print((linear_correct & ~correct).sum(), (~linear_correct & ~correct).sum())
print(pred[[8, 33, 63, 66, 77, 92, 124, 149]])
print(test.targets[[8, 33, 63, 66, 77, 92, 124, 149]])
# @end

assert (~linear_correct & correct).sum() == 687 and (linear_correct & ~correct).sum() == 49

# @listing shift
def shifted(images, dx):
    padded = F.pad(images, (8, 8, 0, 0))
    return padded[:, :, :, 8 - dx:36 - dx]


print("shift  network  p(7)    linear  p(7)")
with torch.no_grad():
    for dx in range(-6, 7):
        moved = shifted(x, dx)
        p = torch.softmax(model(moved), dim=1)[0]
        q = torch.softmax(linear(moved.flatten(start_dim=1)), dim=1)[0]
        cells = (dx, p.argmax().item(), p[7].item(), q.argmax().item(), q[7].item())
        print("{:5}  {:7}  {:.4f}  {:6}  {:.4f}".format(*cells))
# @end

# The ink runs from column 6 to column 21, so six columns either way cuts nothing off, and
# a zero-padded shift and torch.roll give the same image over this range.
inked = f.sum(dim=0).nonzero().flatten()
assert inked[0] == 6 and inked[-1] == 21
with torch.no_grad():
    for dx in range(-6, 7):
        assert torch.equal(shifted(x, dx)[0, 0], torch.roll(f, shifts=dx, dims=1))
        assert abs(shifted(x, dx).sum().item() - f.sum().item()) < 1e-3
    p_cnn = {dx: torch.softmax(model(shifted(x, dx)), dim=1)[0] for dx in (-6, 5, 6)}
    p_lin = {dx: torch.softmax(linear(shifted(x, dx).flatten(start_dim=1)), dim=1)[0]
             for dx in (-4, 5)}
assert abs(p_cnn[5][7].item() - 0.9743) < 1e-3 and abs(p_lin[5][7].item() - 0.1308) < 1e-3
assert abs(p_cnn[-6][7].item() - 0.9965) < 1e-3 and p_cnn[6].argmax() == 5
assert abs(p_cnn[6][7].item() - 0.4769) < 2e-3 and p_lin[-4].argmax() != 7

# @listing cut
with torch.no_grad():
    moved = shifted(x, 6)
    print(model(x)[0, [5, 7]], model(moved)[0, [5, 7]])
    cut = moved.clone()
    cut[:, :, :, 26:] = 0
    same = torch.allclose(model(cut), model(moved), atol=1e-5)
    print(moved[0, 0, :, 26:].sum(), same)
    short = x.clone()
    short[:, :, :, 20:] = 0
    for dx in (0, -6):
        print(dx, torch.softmax(model(shifted(short, dx)), dim=1)[0, 7])
# @end

with torch.no_grad():
    rise = (model(moved) - model(x))[0]
assert abs(rise[5].item() - 10.594) < 0.01 and abs(rise[7].item() + 6.796) < 0.01
assert abs(model(moved)[0, 7].item() - 8.69) < 0.01 and abs(model(moved)[0, 5].item() - 8.77) < 0.01

assert abs(moved[0, 0, :, 26:].sum().item() - 5.2157) < 1e-3
assert abs((x - short).sum().item() - 5.2157) < 1e-3

# @listing bar
def features(images):
    h1 = F.max_pool2d(F.relu(model.conv1(images)), 2)
    return F.max_pool2d(F.relu(model.conv2(h1)), 2)


w = model.fc.weight.detach().view(10, 16, 5, 5)
with torch.no_grad():
    g0, g6 = features(x)[0], features(moved)[0]
print(g0[2, 1])
print(g6[2, 1])
print(w[7, 2, 1])
print(w[5, 2, 1])
print((w[7, 2] * g0[2]).sum(), (w[7, 2] * g6[2]).sum())
print((w[5, 2] * g0[2]).sum(), (w[5, 2] * g6[2]).sum())
# @end

# Second-layer channel 2 accounts for 4.96 of the 10.59 that the logit for 5 gains, more
# than any other channel, and the two largest products for class 5 on the moved digit are
# its cells (1, 4) and (1, 3). Moved six columns left, the bar sits in grid columns 0 and 1.
gain5 = (w[5] * (g6 - g0)).sum(dim=(1, 2))
assert gain5.argmax() == 2 and abs(gain5[2].item() - 4.959) < 0.01
assert abs(gain5.sum().item() - rise[5].item()) < 1e-3
top5 = (w[5] * g6).flatten().topk(2)
assert top5.indices.tolist() == [25 * 2 + 5 * 1 + 4, 25 * 2 + 5 * 1 + 3]
assert abs(top5.values[0].item() - 2.895) < 0.01 and abs(top5.values[1].item() - 2.644) < 0.01
assert w[5, 2].flatten().topk(2).indices.tolist() == [9, 8]  # class 5's two largest weights
with torch.no_grad():
    left = features(shifted(x, -6))[0]
assert left[2, 1, :2].min() > 7 and left[2, 1, 3:].max() == 0
assert w[5, 2, 1, 0] < 0 and w[5, 2, 1, 1] < 0 and w[7, 2, 1, 1] > 0.2
with torch.no_grad():
    assert model(shifted(x, -6))[0, 5] < model(x)[0, 5]  # moved left, the logit for 5 falls

# The check that needs no choice of channel: leave the image alone and slide the unmoved
# digit's sixteen final maps sideways on the 5 x 5 grid (zeros come in at the edge). One cell
# right it is still a 7, two cells right it is a 5, two cells left it is a 7. A shift of
# four columns moves every final map by exactly one cell, so a cell is four pixels.
def slid(maps, cells):
    out = torch.zeros_like(maps)
    if cells > 0:
        out[..., cells:] = maps[..., :-cells]
    else:
        out[..., :cells] = maps[..., -cells:]
    return out


with torch.no_grad():
    answer = {n: model.fc(slid(g0, n).flatten().unsqueeze(0)).argmax().item() for n in (-2, 1, 2)}
    assert answer == {-2: 7, 1: 7, 2: 5}
    g4 = features(shifted(x, 4))[0]
    assert torch.allclose(g4[..., 1:], g0[..., :-1], atol=1e-5)

# Figure 10.4: the bar detector's map averaged over the test set's 7s and over its 5s.
with torch.no_grad():
    bars = features(Xt)[:, 2]

mean5, mean7 = bars[test.targets == 5].mean(dim=0), bars[test.targets == 7].mean(dim=0)
assert sorted(mean5.flatten().topk(2).indices.tolist()) == [8, 9] and mean7.argmax() == 7
# The same is true of the images the layer was trained on (the first 10,000 of them), and
# of the sevens as a group: 783 of the 1,028 test sevens are still called 7 six columns to
# the left, 451 six columns to the right. Over the whole test set, six columns left leaves
# 36.55 percent right and six columns right 25.72 percent (Chapter 15 prints the second).
train = datasets.MNIST("data", train=True, download=True)
with torch.no_grad():
    train_bars = features((train.data[:10000].float() / 255).unsqueeze(1))[:, 2]
    labels = train.targets[:10000]
    top = train_bars[labels == 5].mean(dim=0).flatten().topk(2).indices
    assert sorted(top.tolist()) == [8, 9]
    assert train_bars[labels == 7].mean(dim=0).argmax() == 5 * 1 + 2
    sevens = Xt[test.targets == 7]
    assert len(sevens) == 1028
    assert (model(shifted(sevens, -6)).argmax(dim=1) == 7).sum() == 783
    assert (model(shifted(sevens, 6)).argmax(dim=1) == 7).sum() == 451
    acc = {dx: (model(shifted(Xt, dx)).argmax(dim=1) == test.targets).sum().item()
           for dx in (-6, 6)}
assert acc == {-6: 3655, 6: 2572}
assert abs(4010 / 5258 - 0.76) < 0.005

# ---- Change it and predict: the answers' listings ----

# @listing ans-size
with torch.no_grad():
    big = torch.zeros(1, 1, 32, 32)
    h = F.max_pool2d(F.relu(model.conv1(big)), 2)
    print(F.max_pool2d(F.relu(model.conv2(h)), 2).shape)
    try:
        model(big)
    except RuntimeError as error:
        print(type(error).__name__)
# @end

# @listing ans-wider
class Wide(nn.Module):
    def __init__(self):
        super().__init__()
        self.conv1 = nn.Conv2d(1, 16, kernel_size=3)
        self.conv2 = nn.Conv2d(16, 32, kernel_size=3)
        self.fc = nn.Linear(32 * 5 * 5, 10)


wide = Wide()
print([p.numel() for p in wide.parameters()])
print(sum(p.numel() for p in wide.parameters()))
# @end

# @listing ans-sequential
seq = nn.Sequential(
    model.conv1, nn.ReLU(), nn.MaxPool2d(2),
    model.conv2, nn.ReLU(), nn.MaxPool2d(2),
    nn.Flatten(), model.fc,
)
with torch.no_grad():
    print(torch.equal(seq(x), logits))
# @end
