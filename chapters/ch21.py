"""Chapter 21: The next word.

Run it from the code/ directory: python chapters/ch21.py
"""

# @listing setup
import collections
import math
import random

import torch
import torch.nn.functional as F

import sys
sys.path.append("chapters")  # the book's own modules are in chapters/
from gpt import GPT
from words import ID, NAMES, PLACES, THINGS, VOCAB, decode, encode

torch.set_printoptions(sci_mode=False, linewidth=86)
torch.set_grad_enabled(False)
model = GPT(vocab=55, width=16, layers=2, heads=2, context=16)
model.load_state_dict(torch.load("weights/lm.pt"))
model.eval()
text = "When Mary and John went to the store, John gave a drink to"
ids = torch.tensor(encode(text))
tokens = [VOCAB[i] for i in ids]

stream = [model.tok(ids) + model.pos(torch.arange(14))]
for block in model.blocks:
    stream.append(block(stream[-1].view(1, 14, 16))[0])
print(len(stream), stream[-1].shape)
# @end

# @listing final
h = model.ln(stream[2][13])
E = model.tok.weight
print(h.shape, E.shape)
print(h @ E[ID["Mary"]], h @ E[ID["John"]], h @ E[ID["store"]])
# @end

# @listing logits
logits = h @ E.T
print(logits.shape)
top = logits.topk(5)
print([VOCAB[i] for i in top.indices])
print(top.values)
print(torch.allclose(logits, model(ids.view(1, 14))[0, 13], atol=1e-5))
# @end

# @listing probs
p = torch.softmax(logits, dim=0)
for i in p.topk(5).indices:
    print(f"{VOCAB[i]:8}{p[i].item():.4f}")
# @end

assert abs(p[ID["Mary"]].item() - 0.9940) < 1e-3 and VOCAB[p.topk(2).indices[1]] == "Kate"

# @listing lens
name_ids = [ID[name] for name in NAMES]
print("after       top three                            on names  Mary    rank")
for stage, x in zip(("embeddings", "block 0", "block 1"), stream):
    q = torch.softmax(model.ln(x[13]) @ E.T, dim=0)
    best = q.topk(3)
    top3 = "  ".join(f"{VOCAB[i]} {v:.3f}" for v, i in zip(best.values, best.indices))
    rank, mary = (q > q[ID["Mary"]]).sum().item() + 1, q[ID["Mary"]]
    print(f"{stage:12}{top3:37}{q[name_ids].sum():.3f}     {mary:.4f}  {rank}")
# @end

q0 = torch.softmax(model.ln(stream[1][13]) @ E.T, dim=0)
assert abs(q0[name_ids].sum().item() - 0.596) < 5e-3 and (q0 > q0[ID["Mary"]]).sum().item() == 15
assert [VOCAB[i] for i in q0.topk(5).indices] == ["Anna", "When", "Lucy", "book", "at"]

# @listing every
all_logits = model(ids.view(1, 14))[0]
P = torch.softmax(all_logits, dim=1)
print("pos token  next   probability")
for t in range(14):
    best = P[t].argmax().item()
    print(f"{t:<3}{tokens[t]:7}{VOCAB[best]:7}{P[t, best].item():.2f}")
# @end

# @listing spread
places = [ID[word] for word in PLACES]
print(P[6, places])
print(P[6, places].sum())
print(P[8, ID["Mary"]], P[8, ID["John"]])
# @end

assert abs(P[6, places].sum().item() - 1.0) < 0.01 and abs(P[8, ID["Mary"]].item() - 0.5) < 0.03

# @listing loss
full = torch.tensor(encode(text + " Mary."))
out = model(full[:-1].view(1, 15))[0]
losses = F.cross_entropy(out, full[1:], reduction="none")
print(losses)
print(losses.mean())
print(f"{math.log(16):.4f} {math.log(8):.4f} {math.log(2):.4f}")
# @end

assert (losses < 0.01).sum().item() == 10 and abs(losses.mean().item() - 0.677) < 2e-3

# @listing history
history = torch.load("weights/lm-history.pt")
print(len(history), history[0], history[-100:].mean())
print(f"{math.log(55):.4f}")
# @end

assert abs(history[0].item() - 12.31) < 0.02 and abs(history[-100:].mean().item() - 0.687) < 5e-3

# Where the loss starts: an untrained model with PyTorch's default embedding table (numbers
# of size about 1) scores about 11 on the sentence; the same table times 0.02 scores log 55.
torch.manual_seed(0)
fresh = GPT(vocab=55, width=16, layers=2, heads=2, context=16)
assert abs(fresh.tok.weight.std().item() - 1.03) < 0.01
assert abs(F.cross_entropy(fresh(full[:-1].view(1, 15))[0], full[1:]).item() - 11.10) < 0.01
fresh.tok.weight.mul_(0.02)
assert abs(F.cross_entropy(fresh(full[:-1].view(1, 15))[0], full[1:]).item() - 4.00) < 0.01

# @listing pairs
PAIRS = [(a, b) for a in NAMES for b in NAMES if a != b]
random.Random(0).shuffle(PAIRS)
HELD = set(PAIRS[:40]) | {(b, a) for a, b in PAIRS[:40]}
TRAIN = [pair for pair in PAIRS if pair not in HELD]
print(len(PAIRS), len(HELD), len(TRAIN))
print(("Mary", "John") in TRAIN, sum(a == "Mary" for a, b in TRAIN))
print(f"{math.log(13):.4f}")
# @end

assert (len(PAIRS), len(HELD), len(TRAIN)) == (240, 70, 170)

# @listing held
STORIES = ["When {a} and {b} went to the {p}, {s} gave a {t} to {o}.",
           "After {a} and {b} arrived at the {p}, {s} handed the {t} to {o}.",
           "{a} and {b} were at the {p}. {s} passed a {t} to {o}.",
           "While {a} and {b} sat in the {p}, {s} showed the {t} to {o}."]


def score(pairs, seed=0):
    rng, hits, count = random.Random(seed), 0, 0
    for a, b in sorted(pairs):
        for s, o in ((a, b), (b, a)):
            for story in STORIES:
                p, t = rng.choice(PLACES), rng.choice(THINGS)
                row = encode(story.format(a=a, b=b, s=s, o=o, p=p, t=t))
                guess = model(torch.tensor([row[:-2]]))[0, -1].argmax().item()
                hits += guess == row[-2]
                count += 1
    return hits, count


print(score(TRAIN), score(HELD))
# @end

held_hits, held_count = score(HELD)
assert score(TRAIN) == (1360, 1360) and held_count == 560 and held_hits / held_count > 0.985

# The second name of the sentence: John gets less than 1/13, because some probability goes to
# names that cannot follow "When Mary and" in training: Mary herself and her held-out partners.
never = [b for a, b in sorted(HELD) if a == "Mary"]
assert never == ["Anna", "Lily"] and P[2, name_ids].sum().item() > 0.999
assert abs(P[2, ID["John"]].item() - 0.0715) < 5e-4 and abs(1 / 13 - 0.0769) < 1e-4
assert abs(P[2, ID["Mary"]].item() - 0.0885) < 5e-4
assert abs(P[2, [ID[b] for b in never]].sum().item() - 0.0739) < 5e-4

# Position 15 was never trained: its row is the seed-0 starting row, shrunk by weight decay.
torch.manual_seed(0)
start = GPT(vocab=55, width=16, layers=2, heads=2, context=16).pos.weight[15]
assert F.cosine_similarity(start, model.pos.weight[15], dim=0).item() > 0.9999

# @listing sample
torch.manual_seed(0)
print("T    largest  eight draws")
for T in (0.5, 1.0, 2.0):
    q = torch.softmax(all_logits[6] / T, dim=0)
    draws = torch.multinomial(q, 8, replacement=True)
    print(T, f" {q.max().item():.3f}   ", decode(draws.tolist()))
# @end

# Every one of the 24 draws is a place; the words that are not places hold 0.3 percent of
# the probability at a temperature of 1 and 9 percent at 2.
off = [1 - torch.softmax(all_logits[6] / T, dim=0)[places].sum().item() for T in (0.5, 1.0, 2.0)]
assert off[0] < 1e-4 and abs(off[1] - 0.003) < 1e-3 and abs(off[2] - 0.094) < 5e-3
# After the comma at a temperature of 2, the two names hold 0.72 of the probability; top-k
# with k = 2 keeps exactly those two, and top-p with p = 0.9 keeps eight tokens.
q = torch.softmax(all_logits[8] / 2.0, dim=0)
assert abs((q[ID["Mary"]] + q[ID["John"]]).item() - 0.72) < 5e-3
assert {VOCAB[i] for i in q.topk(2).indices} == {"Mary", "John"}
assert (q.sort(descending=True).values.cumsum(dim=0) < 0.9).sum().item() + 1 == 8

# @listing generate
def generate(prompt, temperature=1.0, limit=16):
    ids = encode(prompt)
    while len(ids) < limit and VOCAB[ids[-1]] != ".":
        logits = model(torch.tensor([ids]))[0, -1]
        if temperature == 0:
            ids.append(logits.argmax().item())
        else:
            q = torch.softmax(logits / temperature, dim=0)
            ids.append(torch.multinomial(q, 1).item())
    return decode(ids)


print(generate("When Lucy and Sam", temperature=0))
torch.manual_seed(1)
for _ in range(3):
    print(generate("When Lucy and Sam"))
# @end

# The parameter count of the whole model, by part.
sizes = {name: param.numel() for name, param in model.named_parameters()}
assert sizes["tok.weight"] + sizes["pos.weight"] == 1136 and sum(sizes.values()) == 7728
assert sum(n for name, n in sizes.items() if name.startswith("blocks.0.")) == 3280
assert sizes["ln.weight"] + sizes["ln.bias"] == 32

# ---- Change it and predict: the answers' listings ----

# @listing ans-swap
def answer(sentence):
    q = torch.softmax(model(torch.tensor([encode(sentence)]))[0, -1], dim=0)
    return VOCAB[q.argmax()], round(q.max().item(), 4)


print(answer("When Mary and John went to the store, Mary gave a drink to"))
print(answer("When John and Mary went to the store, John gave a drink to"))
print(answer("While Rosa and Finn sat in the garden, Finn showed the map to"))
# @end

# @listing ans-floor
SHORT = ["{a} went to the {p} and found a {t}.",
         "{a} gave a {t} to {b} at the {p}.",
         "The {t} was in the {p} when {a} arrived."]
simple = math.log(16) + math.log(15) + 2 * math.log(8) + math.log(2)
print(f"{simple / 15:.4f}")
chance = collections.Counter()
for a, b in TRAIN:
    for p in PLACES:
        for t in THINGS:
            w = 1 / (len(TRAIN) * 8 * 8)
            for short in SHORT:
                chance[short.format(a=a, b=b, p=p, t=t)] += w * 0.25 / 3
            for s, o in ((a, b), (b, a)):
                for story in STORIES:
                    chance[story.format(a=a, b=b, s=s, o=o, p=p, t=t)] += w * 0.75 / 8

first, cost, predicted = collections.Counter(), 0.0, 0.0
for sentence, w in chance.items():
    row = encode(sentence)
    first[row[0]] += w
    cost -= w * math.log(w)
    predicted += w * (len(row) - 1)
cost += sum(w * math.log(w) for w in first.values())
print(len(chance), f"{sum(chance.values()):.4f}")
print(f"{cost / predicted:.4f}")
# @end

floor = cost / predicted
assert abs(floor - 0.6612) < 1e-3 and len(chance) == 99968
# The listings above copy the generator of train_lm.py; these lines check the copy.
source = open("train_lm.py").read()
assert all(f'"{pattern}"' in source for pattern in STORIES + SHORT)
assert "random.Random(0).shuffle(PAIRS)" in source and "filler=0.25" in source
# The model's expected loss on the training text, exactly, and where it exceeds the floor.
prefix = collections.Counter()
by_length = collections.defaultdict(list)
for sentence, w in chance.items():
    row = encode(sentence)
    by_length[len(row)].append((row, w))
    for n in range(1, len(row) + 1):
        prefix[tuple(row[:n])] += w
excess, at_names = 0.0, 0.0
for n, group in by_length.items():
    rows = torch.tensor([row for row, _ in group])
    weight = torch.tensor([w for _, w in group])
    got = F.cross_entropy(model(rows[:, :-1]).flatten(0, 1), rows[:, 1:].flatten(), reduction="none")
    best = torch.tensor([[-math.log(prefix[tuple(row[:k + 1])] / prefix[tuple(row[:k])]) for k in range(1, n)]
                         for row, _ in group])
    over = (got.view(len(group), n - 1) - best) * weight[:, None]
    excess += over.sum().item()
    at_names += over[torch.isin(rows[:, 1:], torch.tensor(name_ids))].sum().item()
assert abs(excess / predicted - 0.0254) < 2e-3 and at_names / excess > 0.9
assert abs(floor + excess / predicted - 0.6866) < 2e-3

# @listing ans-outside
def reads(sentence):
    row = encode(sentence)
    model(torch.tensor([row]))
    found = []
    for layer in range(2):
        for head in range(2):
            w = model.blocks[layer].attn.weights[0, head, -1]
            found.append(f"{layer}.{head} {VOCAB[row[w.argmax()]]} {w.max():.2f}")
    return "   ".join(found)


usual = "Mary and John were at the store. John passed a drink to"
three = "Mary and John and Kate were at the store. John passed a drink to"
for sentence in (usual, three, "The drink gave Mary to"):
    print(len(encode(sentence)), answer(sentence))
    print("  ", reads(sentence))
# @end

assert answer(three)[0] == "letter" and answer(usual)[0] == "Mary"

# @listing ans-cache
def step(token, position, cache):
    x = E[token] + model.pos.weight[position]
    for b, kept in zip(model.blocks, cache):
        q, k, v = b.attn.qkv(b.ln1(x)).view(3, 2, 8)
        kept.append((k, v))
        K = torch.stack([k for k, v in kept], dim=1)
        V = torch.stack([v for k, v in kept], dim=1)
        weights = torch.softmax(K @ q.view(2, 8, 1) / math.sqrt(8), dim=1)
        x = x + b.attn.proj((weights * V).sum(dim=1).view(16))
        x = x + b.proj(F.gelu(b.fc(b.ln2(x)), approximate="tanh"))
    return model.ln(x) @ E.T


cache = ([], [])
for position, token in enumerate(ids):
    last = step(token, position, cache)
print(torch.allclose(last, logits, atol=1e-5), len(cache[0]), cache[0][0][0].shape)
print(sum(range(1, 15)), 14)
# @end
