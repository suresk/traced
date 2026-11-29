"""Chapter 17: An integer is a vector.

Run it from the code/ directory: python chapters/ch17.py
"""

# @listing setup
import torch
import torch.nn.functional as F

import sys
sys.path.append("chapters")  # the book's own modules are in chapters/
from gpt import GPT
from words import ID, NAMES, PLACES, THINGS, VOCAB, encode

torch.set_printoptions(sci_mode=False, linewidth=86)
model = GPT(vocab=55, width=16, layers=2, heads=2, context=16)
model.load_state_dict(torch.load("weights/lm.pt"))
model.eval()
text = "When Mary and John went to the store, John gave a drink to"
ids = torch.tensor(encode(text))
E = model.tok.weight.detach()
print(E.shape)
# @end

# @listing row
print(ID["Mary"])
print(E[12])
# @end

# @listing lookup
e = E[ids]
print(e.shape)
print(torch.equal(e[1], E[12]), torch.equal(e[3], e[9]))
# @end

# @listing module
with torch.no_grad():
    print(torch.equal(model.tok(ids), e))
onehot = F.one_hot(ids, num_classes=55).float()
print(torch.equal(onehot @ E, e))
# @end

# Which rows of the table receive gradient. Through the lookup alone, only the 12 different
# tokens of the sentence. Through the whole model, all 55, because the same table is the
# output layer (Chapter 21).
model.tok(ids).sum().backward()
assert (model.tok.weight.grad.abs().sum(dim=1) > 0).sum() == 12 == len(set(ids.tolist()))
model.zero_grad()
F.cross_entropy(model(ids[:-1].view(1, 13))[0], ids[1:]).backward()
assert (model.tok.weight.grad.abs().sum(dim=1) > 0).all()
model.zero_grad()

# @listing cosine
def cosine(a, b):
    return (a @ b) / (a.norm() * b.norm())


print(cosine(E[ID["Mary"]], E[ID["Kate"]]), cosine(E[ID["Mary"]], E[ID["drink"]]))
print(cosine(E[ID["drink"]], E[ID["book"]]), cosine(E[ID["store"]], E[ID["beach"]]))
# @end

# @listing kinds
kinds = {"names": [ID[w] for w in NAMES], "places": [ID[w] for w in PLACES],
         "things": [ID[w] for w in THINGS]}


def similarity(table):
    unit = table / table.norm(dim=1, keepdim=True)
    return unit @ unit.T


def by_kind(C):
    C = C - torch.eye(55)  # leave out each word's similarity to itself, which is 1
    print("         names  places  things")
    for a, rows in kinds.items():
        line = []
        for b, cols in kinds.items():
            pairs = len(rows) * len(cols) - (len(rows) if a == b else 0)
            line.append(C[rows][:, cols].sum().item() / pairs)
        print(f"{a:8}" + "  ".join(f"{v:+.3f}" for v in line))
# @end

# @listing groups
C = similarity(E)
by_kind(C)
# @end

assert abs(C[ID["Mary"], ID["Kate"]].item() - 0.48) < 0.01 and abs(C[ID["drink"], ID["book"]].item() - 0.67) < 0.01

# @listing before
torch.manual_seed(0)
untrained = GPT(vocab=55, width=16, layers=2, heads=2, context=16)
E0 = untrained.tok.weight.detach()
by_kind(similarity(E0))
# @end

# Seed 0 gives the table training started from: every trained row still points much the same
# way as its starting row, and position row 15, which training never used, has not turned at all.
assert F.cosine_similarity(E, E0, dim=1).min() > 0.7 and F.cosine_similarity(E, E0, dim=1).mean() > 0.9
assert F.cosine_similarity(model.pos.weight[15], untrained.pos.weight[15], dim=0) > 0.9999

# @listing nearest
for word in ("Mary", "drink", "store"):
    sims = C[ID[word]].clone()
    sims[ID[word]] = -1
    top = sims.topk(3)
    near = [f"{VOCAB[i]} {v:.2f}" for v, i in zip(top.values, top.indices)]
    print(f"{word:7}" + "  ".join(near))
# @end

# @listing position
P = model.pos.weight.detach()
print(P.shape)
x = E[ids] + P[:14]
print(x.shape)
print(torch.allclose(x[3] - x[9], P[3] - P[9], atol=1e-6))
print(cosine(e[3], e[9]), cosine(x[3], x[9]))
# @end

assert abs(cosine(x[3], x[9]).item() - 0.2614) < 2e-3
assert torch.allclose(x[13], E[ID["to"]] + P[13]) and ID["to"] == 50
assert abs(C[ID["Mary"], ID["John"]].item() - 0.21) < 0.01

# @listing sizes
print(E.norm(dim=1).mean(), P[:14].norm(dim=1).mean())
print(E.numel(), P.numel(), sum(p.numel() for p in model.parameters()))
# @end

assert E.numel() + P.numel() == 1136 and sum(p.numel() for p in model.parameters()) == 7728
assert 50257 * 768 == 38_597_376 and 1024 * 768 == 786_432

# ---- Change it and predict: the answers' listings ----

# @listing ans-swap
other_order = text.replace("Mary and John", "John and Mary")
swapped = torch.tensor(encode(other_order))
x2 = E[swapped] + P[:14]
print((x2 != x).any(dim=1).nonzero().flatten())
print(torch.equal(x2[1], x[3]))
print(torch.allclose(x2[1] - P[1], x[3] - P[3], atol=1e-6))
# @end

# @listing ans-order
a = (E[ids] + P[:14]).sum(dim=0)
b = (E[swapped] + P[:14]).sum(dim=0)
print(torch.allclose(a, b, atol=1e-5))
print(torch.allclose(E[ids].sum(dim=0), E[swapped].sum(dim=0), atol=1e-5))
c = torch.tensor(encode("Mary gave a drink to John"))
d = torch.tensor(encode("John gave a drink to Mary"))
print(torch.allclose((E[c] + P[:6]).sum(dim=0), (E[d] + P[:6]).sum(dim=0), atol=1e-5))
# @end

with torch.no_grad():  # swapping the first two names leaves the right answer unchanged
    assert VOCAB[model(swapped.view(1, 14))[0, -1].argmax()] == "Mary"

# @listing ans-count
print(55 * 16, 16 * 16, 50257 * 768, 1024 * 768)
print(f"{(50257 * 768 + 1024 * 768) / 124_439_808:.3f}")
# @end
