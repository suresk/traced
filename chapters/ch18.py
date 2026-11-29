"""Chapter 18: Attention, one head at one position.

Run it from the code/ directory: python chapters/ch18.py
"""

# @listing dict
slots = {"giver": "John", "place": "store", "thing": "drink"}
print(slots["giver"])
print(slots.get("who gave it"))
# @end

# @listing toy
import torch

keys = torch.tensor([[2.0, 0.0], [0.0, 1.0], [-1.0, 1.0]])
values = torch.tensor([[10.0, 0.0], [0.0, 10.0], [5.0, 5.0]])
query = torch.tensor([1.0, 1.0])
scores = keys @ query
print(scores)
# @end

# @listing toy-blend
weights = torch.softmax(scores, dim=0)
print(weights)
print(weights @ values)
# @end

assert torch.allclose(weights, torch.tensor([0.665, 0.245, 0.090]), atol=1e-3)
assert torch.allclose(weights @ values, torch.tensor([7.10, 2.90]), atol=5e-3)

# @listing toy-sharp
sharp = torch.softmax(keys @ (2 * query), dim=0)
print(sharp)
print(sharp @ values)
# @end

assert torch.allclose(sharp, torch.tensor([0.867, 0.117, 0.016]), atol=1e-3)

# @listing setup
import math
import random

import sys
sys.path.append("chapters")  # the book's own modules are in chapters/
from gpt import GPT
from words import ID, NAMES, VOCAB, encode

torch.set_printoptions(sci_mode=False, linewidth=86)
model = GPT(vocab=55, width=16, layers=2, heads=2, context=16)
model.load_state_dict(torch.load("weights/lm.pt"))
model.eval()
text = "When Mary and John went to the store, John gave a drink to"
ids = torch.tensor(encode(text))
tokens = [VOCAB[i] for i in ids]
# @end

# @listing stream
block = model.blocks[0]
with torch.no_grad():
    x = model.tok(ids) + model.pos(torch.arange(14))
    u = block.ln1(x)
print(x.shape, u.shape)
# @end

# @listing weights
W, bias = block.attn.qkv.weight.detach(), block.attn.qkv.bias.detach()
print(W.shape)
Wq, bq = W[0:8], bias[0:8]
Wk, bk = W[16:24], bias[16:24]
Wv, bv = W[32:40], bias[32:40]
# @end

# @listing query
q = Wq @ u[13] + bq
print(q)
# @end

# @listing keys
K = u @ Wk.T + bk
print(K.shape)
print(K[9])
print(K[3])
# @end

# @listing score
print(q @ K[9], q @ K[3])
print(q * K[9])
# @end

assert abs((q @ K[9]).item() - 19.88) < 0.02 and abs((q @ K[3]).item() + 0.386) < 0.02, q @ K[3]

# @listing scores
scores = K @ q / math.sqrt(8)
for t in range(7):  # two columns: positions 0 to 6, then 7 to 13
    left = f"{t:<3}{tokens[t]:7}{scores[t].item():7.3f}"
    print(left + f"      {t + 7:<3}{tokens[t + 7]:7}{scores[t + 7].item():7.3f}")
# @end

assert abs(scores[9].item() - 7.030) < 5e-3 and abs(scores[13].item() - 2.508) < 5e-3 and abs(scores[6].item() + 3.703) < 5e-3

# @listing softmax
a = torch.softmax(scores, dim=0)
print(a)
print(a.sum(), a.argmax())
# @end

assert abs(a[9].item() - 0.9665) < 1e-3

# @listing values
V = u @ Wv.T + bv
out = a @ V
print(V.shape)
print(V[9])
print(out)
# @end

# @listing check
with torch.no_grad():
    model(ids.view(1, 14))
print(torch.allclose(block.attn.weights[0, 0, 13], a, atol=1e-5))
# @end

# @listing others
def last_row(sentence):
    with torch.no_grad():
        model(torch.tensor([encode(sentence)]))
    return block.attn.weights[0, 0, -1]


print("at position 9   weight on position 9")
for word in ("Mary", "Kate", "went", "store"):
    row = last_row(text.replace(", John gave", f", {word} gave"))
    print(f"{word:16}{row[9].item():.2f}")
# @end

# Every name at position 9 keeps the largest weight; some other tokens do and some do not.
at9 = {w: last_row(text.replace(", John gave", f", {w} gave"))[9].item() for w in VOCAB if w not in ",."}
assert min(at9[w] for w in NAMES) > 0.66 and at9["store"] < 0.2 and at9["While"] < 0.15

# @listing where
with torch.no_grad():
    every = block.ln1(model.tok.weight[None] + model.pos.weight[:14, None])
    table = (every @ Wk.T + bk) @ q / math.sqrt(8)
is_name = torch.tensor([word in NAMES for word in VOCAB])
print("position  a name there  another token there")
for t in (1, 3, 9, 13):
    print(f"{t:<10}{table[t, is_name].mean():12.2f}{table[t, ~is_name].mean():21.2f}")
# @end

assert every.shape == (14, 55, 16) and table.shape == (14, 55)
assert torch.allclose(table[torch.arange(14), ids], scores, atol=1e-4)  # the sentence's own 14
assert table[9].min() > 1.7 and table[3].max() < 0.8  # any token at 9 beats any token at 3
assert table[9].mean() > table[13].mean() > table[8].mean() + 1  # 9, then 13, then the rest
assert all(table[9].mean() > table[t].mean() + 3.0 for t in range(14) if t not in (9, 13))
assert abs((table[9, is_name].mean() - table[9, ~is_name].mean()).item() - 1.3) < 0.05
assert abs(table[9, ID["store"]].item() - 2.16) < 0.01 and table[9, ID["store"]] < scores[8] < scores[13]
assert (table[13] > table[13, ID["to"]]).sum() == 46 and (table[9] < table[9, ID["store"]]).sum() == 2

# train_lm.py is in code/, not chapters/, and reads a seed from the command line when it is
# imported. A session started in code/ has neither problem; the tools that run this file do.
import sys

sys.path.insert(0, ".")
argv, sys.argv = sys.argv, sys.argv[:1]

# @listing givers
from train_lm import TRAIN_PAIRS, sentence

rng, on_giver, largest = random.Random(1), 0.0, 0
for _ in range(1000):
    story = sentence(rng, TRAIN_PAIRS, filler=0).rsplit(" ", 1)[0]  # no last word
    words = encode(story)
    giver = min(words.index(ID[mark]) for mark in ",." if ID[mark] in words) + 1
    row = last_row(story)
    on_giver += row[giver].item()
    largest += row.argmax().item() == giver
print(f"mean weight on the giver {on_giver / 1000:.2f}, largest in {largest // 10}%")
# @end

sys.argv = argv
assert abs(on_giver / 1000 - 0.83) < 0.01 and largest == 990

# @listing brings
vals = every[9] @ Wv.T + bv
for word in ("John", "Mary", "Kate"):
    print(f"{word:6}" + " ".join(f"{v:6.2f}" for v in vals[ID[word]]))
# @end

assert torch.allclose(vals[ID["John"]], V[9], atol=1e-5)
names9 = vals[is_name] / vals[is_name].norm(dim=1, keepdim=True)
assert (names9 @ names9.T - 2 * torch.eye(16)).max() < 0.9  # no two names bring the same value

# An untrained head (the seed-0 model before training) spreads its weight almost evenly.
torch.manual_seed(0)
fresh = GPT(vocab=55, width=16, layers=2, heads=2, context=16)
with torch.no_grad():
    fresh(ids.view(1, 14))
assert 0.04 < fresh.blocks[0].attn.weights[0, 0, 13].min() and fresh.blocks[0].attn.weights[0, 0, 13].max() < 0.12
with torch.no_grad():
    model(ids.view(1, 14))

# ---- Change it and predict: the answers' listings ----

# @listing ans-toy
for trial in ([0.0, 0.0], [0.0, 2.0]):
    w = torch.softmax(keys @ torch.tensor(trial), dim=0)
    print(trial, w, w @ values)
# @end

# @listing ans-uniform
flat = torch.softmax(torch.zeros(14), dim=0)
print(flat[0])
print(torch.allclose(flat @ V, V.mean(dim=0)))
# @end

# @listing ans-scale
print(torch.softmax(K @ q, dim=0)[9])
print(torch.softmax(K @ q / 8, dim=0)[9])
# @end

# @listing ans-early
q5 = Wq @ u[5] + bq
early = torch.softmax(K[:6] @ q5 / math.sqrt(8), dim=0)
print(early)
print(tokens[5], "->", tokens[early.argmax()])
# @end
