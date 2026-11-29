"""Chapter 15: What it learned.

Run it from the code/ directory: python chapters/ch15.py
"""

# @listing setup
import torch
import torch.nn.functional as F
from torch import nn
from torchvision import datasets

import sys
sys.path.append("chapters")  # the book's own modules are in chapters/
from cnn import Net

torch.set_printoptions(sci_mode=False, linewidth=86)
test = datasets.MNIST("data", train=False, download=True)
Xt = (test.data.float() / 255).unsqueeze(1)
Yt = test.targets
model = Net()
model.load_state_dict(torch.load("weights/cnn.pt"))
model.eval()
with torch.no_grad():
    Lt = model(Xt)
pred = Lt.argmax(dim=1)
print((pred == Yt).sum())
# @end

# @listing features
def features(images):
    h = F.max_pool2d(F.relu(model.conv1(images)), 2)
    return F.max_pool2d(F.relu(model.conv2(h)), 2)


with torch.no_grad():
    H = features(Xt[:2000])
print(H.shape)
best = H[:, 2].flatten().argmax().item()
n, i, j = best // 25, best % 25 // 5, best % 5
print(n, (i, j), H[n, 2, i, j], Yt[n])
print(H[0, 2, 1, 1])
# @end

assert n == 860 and (i, j) == (4, 3) and abs(H[n, 2, i, j].item() - 9.0503) < 2e-3
assert abs(H[0, 2, 1, 1].item() - 7.6083) < 2e-3

# @listing confusion
C = torch.bincount(10 * Yt + pred, minlength=100).view(10, 10)
print(C)
print(C.sum(), C.diag().sum())
# @end

assert C[4, 9] == 20 and C[7, 9] == 14 and C[5, 3] == 9 and C[2, 8] == 8 and C[7, 2] == 8 and C[9, 4] == 1
assert C.sum() - C.diag().sum() == 164 and 164 / 20 == 8.2

# @listing perclass
print("images", C.sum(dim=1))
print("right ", C.diag() / C.sum(dim=1))
print("wrong ", C.sum(dim=0) - C.diag())
# @end

recall = C.diag() / C.sum(dim=1)
assert recall.argmin() == 4 and recall.argmax() == 1 and abs(recall[4].item() - 0.9725) < 1e-4
assert abs(recall[1].item() - 0.9930) < 1e-4
assert (C.sum(dim=0) - C.diag())[9] == 44 and (C.sum(dim=0) - C.diag())[8] == 32
assert (C.sum(dim=0) - C.diag())[4] == 4 and C.sum(dim=0)[9] == 1041 and abs(997 / 1041 - 0.958) < 1e-3

# @listing confident
conf = torch.softmax(Lt, dim=1).max(dim=1).values
wrong = pred != Yt
print(conf[~wrong].mean(), conf[wrong].mean())
sure = conf > 0.9
print(sure.sum(), (sure & wrong).sum())
print(conf[sure].mean(), (~wrong)[sure].float().mean())
print(conf.mean(), (~wrong).float().mean())
# @end

assert sure.sum() == 9509 and (~sure).sum() == 491 and (~sure & wrong).sum() == 135
assert (sure & wrong).sum() == 29 and wrong.sum() == 164

# @listing shift
def shifted(images, dx):
    padded = F.pad(images, (8, 8, 0, 0))  # eight blank columns on each side
    return padded[:, :, :, 8 - dx:36 - dx]


def accuracy(net, images):
    with torch.no_grad():
        return (net(images).argmax(dim=1) == Yt).float().mean().item()


linear = nn.Sequential(nn.Flatten(), nn.Linear(784, 10))
linear[1].load_state_dict(torch.load("weights/linear.pt"))
print("         network         linear classifier")
print("columns  left    right   left    right")
for k in range(7):
    moved = (shifted(Xt, -k), shifted(Xt, k))
    row = [accuracy(net, images) for net in (model, linear) for images in moved]
    print(f"{k}        " + "  ".join(f"{a:.4f}" for a in row))
# @end

# Our 7 (Chapter 10): five columns right is still a 7, six right is a 5, six left is a 7.
with torch.no_grad():
    p_r5 = torch.softmax(model(shifted(Xt[:1], 5)), dim=1)[0]
    p_r6 = torch.softmax(model(shifted(Xt[:1], 6)), dim=1)[0]
    p_l6 = torch.softmax(model(shifted(Xt[:1], -6)), dim=1)[0]
assert abs(p_r5[7].item() - 0.974) < 2e-3 and p_r6.argmax() == 5 and abs(p_l6[7].item() - 0.9965) < 2e-3
assert abs(accuracy(model, shifted(Xt, 6)) - 0.2572) < 1e-3 and abs(accuracy(model, shifted(Xt, -6)) - 0.3655) < 1e-3

# @listing cells
def answers(maps):
    return (model.fc(maps.flatten(start_dim=1)).argmax(dim=1) == Yt).float().mean()


with torch.no_grad():
    H0 = features(Xt)
    right, left = features(shifted(Xt, 4)), features(shifted(Xt, -4))
print(torch.allclose(right[:, :, :, 1:], H0[:, :, :, :4], atol=1e-4))
print(torch.allclose(left[:, :, :, :4], H0[:, :, :, 1:], atol=1e-4))
back_r, back_l = torch.zeros_like(H0), torch.zeros_like(H0)
back_r[:, :, :, :4] = right[:, :, :, 1:]  # every map one cell back to the left
back_l[:, :, :, 1:] = left[:, :, :, :4]  # every map one cell back to the right
print("four right:", answers(right), "moved back:", answers(back_r))
print("four left: ", answers(left), "moved back:", answers(back_l))
# @end

assert abs(answers(back_r).item() - 0.9212) < 1e-3 and abs(answers(back_l).item() - 0.9770) < 1e-3
# The image's last two columns are in no receptive field (Chapter 9): blanking them changes no logit.
with torch.no_grad():
    cut = Xt.clone()
    cut[:, :, :, 26:] = 0
    assert torch.allclose(model(cut), Lt, atol=1e-4) and (model(cut).argmax(dim=1) == pred).all()

# @listing centered
train = datasets.MNIST("data", train=True, download=True)
ink = (train.data.float() / 255).sum(dim=1)  # [60000, 28]: the ink in each column
center = (ink * torch.arange(28)).sum(dim=1) / ink.sum(dim=1)
print(center.min(), center.mean(), center.max())
# @end

assert center.min() > 13.45 and center.max() < 14.55

# @listing unlike
torch.manual_seed(0)
noise = torch.rand(1000, 1, 28, 28)
letter = torch.zeros(1, 1, 28, 28)
letter[0, 0, 4:7, 6:22] = 1.0  # the bar of a capital T
letter[0, 0, 4:24, 12:15] = 1.0  # and its stem
with torch.no_grad():
    p_noise = torch.softmax(model(noise), dim=1)
    p_blank = torch.softmax(model(torch.zeros(1, 1, 28, 28)), dim=1)
    p_letter = torch.softmax(model(letter), dim=1)
print(torch.bincount(p_noise.argmax(dim=1), minlength=10))
print(p_noise.max(dim=1).values.mean())
print(p_blank.argmax(), p_blank.max())
print(p_letter.argmax(), p_letter.max())
# @end

assert torch.bincount(p_noise.argmax(dim=1), minlength=10)[8] == 888
assert p_letter.argmax() == 8 and abs(p_letter.max().item() - 0.9605) < 2e-3

# ---- Change it and predict: the answers' listings ----

# @listing ans-rows
print(C[4], C[4].sum())
print(C[:, 9], C[:, 9].sum())
# @end

# @listing ans-invert
with torch.no_grad():
    answers_inv = model(1 - Xt).argmax(dim=1)
print((answers_inv == Yt).float().mean())
print(torch.bincount(answers_inv, minlength=10))
# @end

assert torch.bincount(answers_inv, minlength=10)[0] == 2686
# The answer's account of the reversal: an edge filter's weights add to about zero, an ink
# detector's are positive (first-layer filters 2 and 7; 5 and 6, as Chapter 7 named them).
W1 = model.conv1.weight.detach()[:, 0]
assert abs(W1[7].sum()) < 0.05 and abs(W1[2].sum()) < 0.15 and W1[6].min() > 0 and W1[5].min() > -0.05

# @listing ans-turn
with torch.no_grad():
    for turns in (1, 2):
        turned = torch.rot90(Xt, turns, dims=(2, 3))
        ok = model(turned).argmax(dim=1) == Yt
        print(turns, ok.float().mean())
print(torch.stack([ok[Yt == d].float().mean() for d in range(10)]))
# @end

# @listing ans-vertical
def shifted_down(images, dy):
    padded = F.pad(images, (0, 0, 8, 8))
    return padded[:, :, 8 - dy:36 - dy, :]


for dy in (-4, -2, 2, 4):
    print(dy, f"{accuracy(model, shifted_down(Xt, dy)):.4f}")
inked = Xt[:, 0] > 0
wide, tall = inked.any(dim=1).sum(dim=1), inked.any(dim=2).sum(dim=1)
print(wide.float().mean(), tall.float().mean())
# @end
