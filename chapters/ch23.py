"""Chapter 23: A sentence through GPT-2.

Run it from the code/ directory: python chapters/ch23.py
It needs weights/gpt2.safetensors; see chapters/gpt2.py for the download command.
"""

# @listing file
from safetensors.torch import load_file

theirs = load_file("weights/gpt2.safetensors")
print(len(theirs), sum(name.endswith(".attn.bias") for name in theirs))
for name in ("wte.weight", "wpe.weight", "h.0.attn.c_attn.weight", "h.0.ln_1.bias",
             "h.0.attn.bias"):
    print(f"{name:26}{tuple(theirs[name].shape)}")
# @end

# The twelve attn.bias tensors are Chapter 19's mask: a lower triangle of ones.
import torch

assert torch.equal(theirs["h.0.attn.bias"][0, 0], torch.tril(torch.ones(1024, 1024)))
assert not any(name.startswith("lm_head") for name in theirs)  # no separate output matrix

# @listing load
import math

import tiktoken
import torch
import torch.nn.functional as F

import sys
sys.path.append("chapters")  # the book's own modules are in chapters/
from gpt2 import load_gpt2

torch.set_printoptions(sci_mode=False, linewidth=86)
torch.set_grad_enabled(False)
model = load_gpt2()
print(sum(p.numel() for p in model.parameters()), len(list(model.parameters())))
print(len(model.blocks), model.tok.weight.shape, model.pos.weight.shape)
# @end

assert sum(p.numel() for p in model.parameters()) == 124_439_808
assert len(list(model.parameters())) == 148 and 124_439_808 // 7728 == 16_102

# @listing neighbors
enc = tiktoken.get_encoding("gpt2")
E = model.tok.weight
unit = E / E.norm(dim=1, keepdim=True)
for word in (" Mary", " store", " drink", " gave"):
    i = enc.encode(word)[0]
    sims = unit @ unit[i]
    sims[i] = -1
    top = sims.topk(4)
    pairs = zip(top.values, top.indices.tolist())
    print(f"{word!r:9}" + "  ".join(f"{enc.decode([j])!r} {v:.2f}" for v, j in pairs))
# @end

# @listing sentence
text = "When Mary and John went to the store, John gave a drink to"
ids = torch.tensor(enc.encode(text))
tokens = [enc.decode([i]) for i in ids]
logits = model(ids.view(1, 14))[0]
print(logits.shape)
p = torch.softmax(logits[13], dim=0)
for i in p.topk(5).indices:
    print(f"{enc.decode([i])!r:9}{p[i].item():.4f}")
# @end

MARY, JOHN = enc.encode(" Mary")[0], enc.encode(" John")[0]
assert abs(p[MARY].item() - 0.4460) < 2e-3 and abs(p[JOHN].item() - 0.0600) < 2e-3
assert 7 < p[MARY].item() / p[JOHN].item() < 8  # "about seven times"

# @listing generate
def generate(prompt, count):
    ids = enc.encode(prompt)
    for _ in range(count):
        ids.append(model(torch.tensor([ids]))[0, -1].argmax().item())
    return enc.decode(ids)


import textwrap

print(textwrap.fill(generate(text, 12), width=80))
# @end

# @listing lens
x = model.tok(ids) + model.pos(torch.arange(14))
print("block  top token    its p    Mary    John")
for layer, block in enumerate(model.blocks):
    x = block(x.view(1, 14, 768))[0]
    q = torch.softmax(model.ln(x[13]) @ E.T, dim=0)
    best = q.argmax().item()
    word, names = enc.decode([best]), f"{q[MARY].item():.4f}  {q[JOHN].item():.4f}"
    print(f"{layer:<7}{word!r:13}{q[best].item():.3f}   {names}")
# @end

# @listing weights
A = torch.stack([block.attn.weights[0] for block in model.blocks])
print(A.shape)
# @end


# @listing heads
def most(source, target, count):
    top = A[:, :, source, target].flatten().topk(count)
    pairs = zip(top.values, top.indices.tolist())
    return "  ".join(f"{i // 12}.{i % 12} {v:.2f}" for v, i in pairs)


print("to Mary:        ", most(13, 1, 6))
print("to second John: ", most(13, 9, 4))
# @end

# @listing early
print("to first John:  ", most(9, 3, 4))
print("to went:        ", most(9, 4, 4))
rest = ((0, 10, 3), (5, 9, 4), (6, 9, 4))
rest = "  ".join(f"{l}.{h} {A[l, h, 9, target].item():.2f}" for l, h, target in rest)
print("three more:     ", rest)
# @end

# @listing run
seen = {}


def run(ids, knock=(), fill=None, at=-1):
    T = len(ids)
    x = model.tok(ids) + model.pos(torch.arange(T))
    future = torch.triu(torch.ones(T, T, dtype=torch.bool), diagonal=1)
    outs, weights = [], []
    for layer, b in enumerate(model.blocks):
        q, k, v = b.attn.qkv(b.ln1(x)).view(T, 3, 12, 64).permute(1, 2, 0, 3)
        scores = q @ k.transpose(-2, -1) / math.sqrt(64)
        weights.append(scores.masked_fill(future, -math.inf).softmax(dim=-1))
        out = weights[-1] @ v
        for head in [h for (l, h) in knock if l == layer]:
            out[head, at] = 0.0 if fill is None else fill[layer, head, at]
        outs.append(out)
        x = x + b.attn.proj(out.transpose(0, 1).reshape(T, 768))
        x = x + b.proj(F.gelu(b.fc(b.ln2(x)), approximate="tanh"))
    seen.update(outs=torch.stack(outs), weights=torch.stack(weights), stream=x[-1])
    return model.ln(x[-1]) @ E.T


base = run(ids)
print(torch.allclose(base, logits[13], atol=1e-3), base[MARY] - base[JOHN])
# @end

assert abs((base[MARY] - base[JOHN]).item() - 2.006) < 5e-3

# @listing groups
GIVER = ((8, 6), (8, 10), (7, 9))
MOVERS = ((9, 6), (9, 9), (10, 0))
NEGATIVE = ((10, 7), (11, 10))
# @end


# @listing knock
def report(*knock, case=(ids, MARY, JOHN)):
    tokens, right, wrong = case
    z = run(tokens, knock)
    lead = (z[right] - z[wrong]).item()
    chance = torch.softmax(z, dim=0)[right].item()
    name = " ".join(f"{layer}.{head}" for layer, head in knock)
    top = enc.decode([z.argmax().item()])
    print(f"{name:15}{lead:5.2f}   {chance:.3f}   {top!r}")
    return lead


print("removed         lead   P(Mary)  top answer")
report()
for knock in GIVER + ((8, 5),) + NEGATIVE + MOVERS + ((10, 1),):
    report(knock)
for group in (GIVER, NEGATIVE, MOVERS):
    report(*group)
# @end


def lead_without(*knock, at=-1):
    z = run(ids, knock, at=at)
    return (z[MARY] - z[JOHN]).item()


def chance_without(*knock):
    return torch.softmax(run(ids, knock), dim=0)[MARY].item()


LEAD = lead_without()
# The giver heads: each one's removal lowers the lead, and 8.5's does nothing.
assert all(1.5 < lead_without(h) < 1.8 for h in GIVER) and abs(lead_without((8, 5)) - LEAD) < 0.05
assert abs(lead_without(*GIVER) - 1.00) < 0.03                  # "halves the lead"
# The negative heads: removal raises both the lead and Mary's probability.
assert lead_without((10, 7)) > 2.65 and lead_without((11, 10)) > 2.5
assert chance_without((10, 7)) > 0.62 and chance_without((11, 10)) > 0.70
assert chance_without(*NEGATIVE) > 0.85
# Block 11 lowered Mary from 0.61 to 0.45 in the lens; without 11.10 she ends above 0.61.
assert chance_without((11, 10)) > 0.6071
# The name movers: no single removal costs more than about a quarter of the lead.
assert all(lead_without(h) > 1.45 for h in MOVERS) and lead_without(*MOVERS) > 1.6
assert enc.decode([run(ids, MOVERS).argmax().item()]) == " Mary"
assert abs(lead_without((10, 0)) - 1.66) < 0.02 and abs(lead_without(*MOVERS) - 1.69) < 0.02
assert all(lead_without(h) > LEAD for h in ((9, 6), (9, 9), (10, 1)))  # "doesn't fall at all"
# Removing 8.10 lowers the lead and raises Mary's probability: the two columns can disagree.
assert lead_without((8, 10)) < LEAD and chance_without((8, 10)) > 0.446

# @listing push
def pushes(right, wrong):
    last = seen["stream"]
    toward = model.ln.weight * (E[right] - E[wrong]) / last.std(unbiased=False)
    toward = toward - toward.mean()
    table = torch.zeros(12, 12)
    for layer, b in enumerate(model.blocks):
        for head in range(12):
            solo = torch.zeros(12, 64)
            solo[head] = seen["outs"][layer, head, -1]
            table[layer, head] = (solo.reshape(768) @ b.attn.proj.weight.T) @ toward
    return table, last @ toward + model.ln.bias @ (E[right] - E[wrong])


run(ids)
push, total = pushes(MARY, JOHN)
print(total)
print("head    to Mary  push")
for layer, head in NEGATIVE + MOVERS + ((10, 1),) + GIVER:
    name, weight = f"{layer}.{head}", A[layer, head, 13, 1].item()
    print(f"{name:8}{weight:.2f}     {push[layer, head].item():+.2f}")
# @end

assert abs(total.item() - 2.006) < 5e-3
flat = push.flatten()
assert flat.argmax().item() == 9 * 12 + 6 and flat.argmin().item() == 10 * 12 + 7
assert abs(push[9, 6].item() - 1.16) < 0.02 and abs(push[10, 7].item() + 1.03) < 0.02
# Figure 23.2: the ten heads whose push is larger than 0.4 either way are all in blocks 9 to
# 11, and no head in blocks 0 to 8 pushes by more than 0.3.
strong = (push.abs() > 0.4).nonzero().tolist()
assert len(strong) == 10 and all(layer >= 9 for layer, _ in strong)
assert push[:9].abs().max().item() < 0.31
# The giver heads' own push is +0.47 in all; removing them cost the lead 1.0.
giver_push = sum(push[l, h] for l, h in GIVER).item()
assert abs(giver_push - 0.47) < 0.02 and LEAD - lead_without(*GIVER) > 2 * giver_push

# The other heads make up for missing name movers. With 9.6, 9.9 and 10.0 removed, their
# push of +2.31 is gone and the other heads' push rises from 0.92; the lead falls by far
# less than 2.31. The largest rises are named in the text.
def movers_and_rest(table):
    mine = sum(table[layer, head] for layer, head in MOVERS)
    return mine.item(), (table.sum() - mine).item()


before = movers_and_rest(push)
run(ids, MOVERS)
without, _ = pushes(MARY, JOHN)
after = movers_and_rest(without)
gain = (without - push).flatten().topk(4)
RISERS = [(i // 12, i % 12) for i in gain.indices.tolist()]
assert abs(before[0] - 2.31) < 0.02 and after[0] == 0 and abs(before[1] - 0.92) < 0.02
assert abs(after[1] - 2.82) < 0.03 and abs(lead_without(*MOVERS) - 1.69) < 0.02
assert RISERS == [(10, 10), (11, 2), (10, 7), (10, 1)]
run(ids)

# @listing steer
LATE = MOVERS + NEGATIVE


def aim(knock=()):
    run(ids, knock)
    w = seen["weights"]
    to_mary = sum(w[l, h, 13, 1] for l, h in LATE) / 5
    to_john = sum(w[l, h, 13, 3] + w[l, h, 13, 9] for l, h in LATE) / 5
    return f"Mary {to_mary.item():.2f}  John {to_john.item():.2f}"


print(f"{'intact':22}{aim()}")
print(f"{'without 8.6 8.10 7.9':22}{aim(GIVER)}")
# @end

# @listing six
def story(a, b, giver, place=" store", thing=" drink"):
    ids = enc.encode(f"When{a} and{b} went to the{place},{giver} gave a{thing} to")
    other = a if giver == b else b
    return torch.tensor(ids), enc.encode(other)[0], enc.encode(giver)[0]


cases = [story(" Mary", " John", " John"),
         story(" Mary", " John", " Mary"),
         story(" John", " Mary", " John"),
         story(" Anna", " Tom", " Tom", " park", " ball"),
         story(" Lily", " Omar", " Omar", " park", " book"),
         story(" Sarah", " David", " David", " school", " book")]
crowd = [" Peter", " Kate", " James", " Alice", " Paul", " Emma", " Lucy", " Mark",
         " George"]
ref = []
for i in range(9):
    run(story(crowd[i], crowd[i - 3], crowd[i - 6])[0])
    ref.append(seen["outs"])
usual = torch.stack(ref).mean(dim=0)
print(usual.shape)
# @end

assert all(len(c[0]) == 14 for c in cases) and torch.equal(cases[0][0], ids)
assert all(len(enc.encode(name)) == 1 for name in crowd)
# In every case the giver's second mention is at position 9.
assert all(c[0][9].item() == c[2] for c in cases)

# @listing removals
EARLY = ((0, 1), (0, 10), (3, 0), (5, 5), (5, 8), (5, 9), (6, 9))
ODD = ((0, 5), (1, 11))
groups = (("nothing", (), -1), ("early", EARLY, 9), ("0.5 1.11", ODD, 9),
          ("giver", GIVER, -1), ("movers", MOVERS, -1), ("negative", NEGATIVE, -1))
# @end


# @listing table
def table(fill=None):
    answers = "  ".join(f"{enc.decode([right]):10}" for _, right, _ in cases)
    print(f"removed   {answers}".rstrip())
    for label, knock, at in groups:
        cells = []
        for ids, right, wrong in cases:
            z = run(ids, knock, fill, at)
            chance = torch.softmax(z, dim=0)[right].item()
            cells.append(f"{(z[right] - z[wrong]).item():5.2f} {chance:.2f}")
        print(f"{label:10}" + "  ".join(cells))


table()
print()
table(usual)
# @end

# ---- What holds on all six sentences, with either way of removing a head ----


def measure(case, knock=(), fill=None, at=-1):
    ids, right, wrong = case
    z = run(ids, knock, fill, at)
    top = enc.decode([z.argmax().item()])
    return (z[right] - z[wrong]).item(), torch.softmax(z, dim=0)[right].item(), top


NAMES = {" Mary", " John", " Anna", " Tom", " Lily", " Omar", " Sarah", " David"}
for case in cases:
    lead, chance, top = measure(case)
    assert top in NAMES and lead > 1.7                       # intact: the right name is on top
    for fill in (None, usual):
        assert measure(case, NEGATIVE, fill)[1] > chance + 0.2   # negative heads: p rises
        assert measure(case, GIVER, fill)[0] < 0.75 * lead       # giver heads: lead falls
        assert measure(case, EARLY, fill, 9)[0] < 0.55 * lead    # early heads: lead falls
        assert abs(measure(case, ODD, fill, 9)[0] - lead) < 0.35  # 0.5 and 1.11: nothing
        assert measure(case, MOVERS, fill)[0] > 1.6              # movers: the lead survives
    assert measure(case, MOVERS, usual)[1] < chance - 0.08   # movers, mean ablation: p falls
# The movers' effect on the lead goes both ways, with either method.
for fill in (None, usual):
    changes = [measure(c, MOVERS, fill)[0] - measure(c)[0] for c in cases]
    assert sum(d > 0.2 for d in changes) == 2 and sum(d < -0.1 for d in changes) >= 3, changes
    assert min(changes) > -0.9
# On the six sentences the movers' combined push runs from +0.40 to +4.91.
combined = []
for ids6, right, wrong in cases:
    run(ids6)
    combined.append(sum(pushes(right, wrong)[0][l, h] for l, h in MOVERS).item())
assert abs(min(combined) - 0.40) < 0.02 and abs(max(combined) - 4.91) < 0.02
# Zero-ablated, the movers' removal raises the right name's probability on one sentence.
assert sum(measure(c, MOVERS)[1] > measure(c)[1] for c in cases) == 1

# Attention, pushes, steering and compensation on all six.
for case in cases:
    ids6, right, wrong = case
    toks = ids6.tolist()
    first, receiver = toks.index(wrong), toks.index(right)
    for fill in (None, usual):
        run(ids6)
        w, (table0, _) = seen["weights"], pushes(right, wrong)
        if fill is None:
            assert min(w[0, 1, 9, first], w[3, 0, 9, first], w[5, 5, 9, first + 1]) > 0.45
            assert w[8, 6, 13, 9] > 0.5 and w[7, 9, 13, 9] > 0.3 and w[8, 10, 13, 9] > 0.25
            assert w[10, 7, 13, receiver] > 0.45 and w[11, 10, 13, receiver] > 0.35
            assert table0[10, 7] < -0.1 and sum(table0[l, h] for l, h in MOVERS) > 0.35
        late0 = sum(w[l, h, 13, receiver] for l, h in LATE) / 5
        wrong0 = sum(w[l, h, 13, first] + w[l, h, 13, 9] for l, h in LATE) / 5
        run(ids6, GIVER, fill)
        w = seen["weights"]
        late1 = sum(w[l, h, 13, receiver] for l, h in LATE) / 5
        wrong1 = sum(w[l, h, 13, first] + w[l, h, 13, 9] for l, h in LATE) / 5
        assert late1 < late0 - 0.1 and wrong1 > wrong0 + 0.1   # giver heads steer the late heads
        run(ids6, MOVERS, fill)
        table1, _ = pushes(right, wrong)
        rest0 = table0.sum() - sum(table0[l, h] for l, h in MOVERS)
        rest1 = table1.sum() - sum(table1[l, h] for l, h in MOVERS)
        assert rest1 - rest0 > 0.95                            # the other heads make up for it

# Head 11.10 pushes against the right name on five of the six (not when Mary gives).
against = []
for ids6, right, wrong in cases:
    run(ids6)
    against.append(pushes(right, wrong)[0][11, 10].item() < 0)
assert against == [True, False, True, True, True, True]
# Intact, the six leads run from 1.79 to 3.66 and the right name's probability from 0.30 to 0.45.
assert all(1.78 < measure(c)[0] < 3.67 and 0.295 < measure(c)[1] < 0.45 for c in cases)
assert all(measure(c, NEGATIVE, f)[1] > 0.55 for c in cases for f in (None, usual))
run(ids)

# Many heads rest on the first token: from the last position, blocks 7 to 11 average 0.55.
assert abs(A[7:, :, 13, 0].mean().item() - 0.55) < 0.01

# ---- Change it and predict: the answers' listings ----

# @listing ans-loss
full = enc.encode(text + " Mary.")
targets = torch.tensor(full[1:])
predicted = model(torch.tensor([full[:-1]]))[0]
losses = F.cross_entropy(predicted, targets, reduction="none")
print("after    next     loss")
for t, loss in enumerate(losses):
    after, following = enc.decode([full[t]]), enc.decode([full[t + 1]])
    print(f"{after!r:9}{following!r:9}{loss.item():.4f}")
mean = losses.mean().item()
print(f"{mean:.4f} {math.exp(mean):.1f} {math.log(50257):.2f}")
# @end

assert losses.argmin().item() == 13 and abs(losses[13].item() - 0.8074) < 2e-3  # " Mary"
assert sorted((losses < 1).nonzero().flatten().tolist()) == [4, 7, 12, 13]
assert abs(losses[13].item() + math.log(p[MARY].item())) < 1e-3

# @listing ans-giver
gives = cases[1]  # "When Mary and John went to the store, Mary gave a drink to"
print("removed         lead   P(John)  top answer")
report(case=gives)
for knock in GIVER + NEGATIVE + MOVERS:
    report(knock, case=gives)
run(gives[0])
theirs, _ = pushes(gives[1], gives[2])
movers = "  ".join(f"{l}.{h} {theirs[l, h].item():+.2f}" for l, h in MOVERS)
print("push toward John: ", movers)
# @end

assert theirs[9, 6] < -0.3 and theirs[10, 0] < -0.25 and theirs[9, 9] > 1
run(ids)

# @listing ans-third
def top4(prompt):
    q = torch.softmax(model(torch.tensor([enc.encode(prompt)]))[0, -1], dim=0)
    best = q.topk(4)
    pairs = zip(best.values, best.indices.tolist())
    return "  ".join(f"{enc.decode([i])!r} {v:.3f}" for v, i in pairs)


print(top4("When Mary and John went to the store, Peter gave a drink to"))
# @end

# @listing ans-facts
def rank(prompt, word):
    q = torch.softmax(model(torch.tensor([enc.encode(prompt)]))[0, -1], dim=0)
    i = enc.encode(word)[0]
    return f"{word!r} is number {(q > q[i]).sum().item() + 1}, at {q[i].item():.3f}"


facts = (("The capital of France is", " Paris"), ("Two plus two equals", " four"),
         ("The opposite of hot is", " cold"))
for prompt, word in facts:
    print(top4(prompt))
    print("   ", rank(prompt, word))
# @end
