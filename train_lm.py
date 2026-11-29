"""Trains the small language model of Part IV and writes weights/lm.pt.

The training text is generated: sentences from a handful of templates in which two people
are named and one of them gives something to the other, so that the last word can be
predicted only by working out which name has not been repeated. The book loads the shipped
weights. Not bit-for-bit reproducible across machines.

    python train_lm.py [seed]
"""
import random
import sys

import torch
import torch.nn.functional as F

from chapters.gpt import GPT
from chapters.words import NAMES, PLACES, THINGS, VOCAB, encode

SEED = int(sys.argv[1]) if len(sys.argv) > 1 else 0
WIDTH, LAYERS, HEADS, CONTEXT, STEPS = 16, 2, 2, 16, 6000
TEMPLATES = [
    "When {a} and {b} went to the {p}, {s} gave a {t} to {o}.",
    "After {a} and {b} arrived at the {p}, {s} handed the {t} to {o}.",
    "{a} and {b} were at the {p}. {s} passed a {t} to {o}.",
    "While {a} and {b} sat in the {p}, {s} showed the {t} to {o}.",
]
FILLER = [
    "{a} went to the {p} and found a {t}.",
    "{a} gave a {t} to {b} at the {p}.",
    "The {t} was in the {p} when {a} arrived.",
]
PAIRS = [(a, b) for a in NAMES for b in NAMES if a != b]
random.Random(0).shuffle(PAIRS)
HELD = set(PAIRS[:40]) | {(b, a) for a, b in PAIRS[:40]}  # pairs of names never trained on
TRAIN_PAIRS = [p for p in PAIRS if p not in HELD]


def sentence(rng, pairs, filler=0.25):
    a, b = rng.choice(pairs)
    p, t = rng.choice(PLACES), rng.choice(THINGS)
    if rng.random() < filler:
        return rng.choice(FILLER).format(a=a, b=b, p=p, t=t)
    s = rng.choice([a, b])
    return rng.choice(TEMPLATES).format(a=a, b=b, s=s, o=b if s == a else a, p=p, t=t)


def batch(rng, n):
    rows = [encode(sentence(rng, TRAIN_PAIRS)) for _ in range(n)]
    ids = torch.full((n, CONTEXT), -1)
    for i, row in enumerate(rows):
        ids[i, : len(row)] = torch.tensor(row)
    return ids


@torch.no_grad()
def held_out_accuracy(model, n=500):
    rng, hit = random.Random(123), 0
    held = sorted(HELD)
    for _ in range(n):
        ids = encode(sentence(rng, held, filler=0))
        hit += model(torch.tensor([ids[:-2]]))[0, -1].argmax().item() == ids[-2]
    return hit / n


if __name__ == "__main__":
    torch.manual_seed(SEED)
    rng = random.Random(SEED)
    model = GPT(len(VOCAB), WIDTH, LAYERS, HEADS, CONTEXT)
    opt = torch.optim.AdamW(model.parameters(), lr=3e-3, weight_decay=0.01)
    schedule = torch.optim.lr_scheduler.OneCycleLR(opt, 3e-3, total_steps=STEPS)
    losses = []
    for step in range(STEPS):
        ids = batch(rng, 64)
        inputs, targets = ids[:, :-1].clamp(min=0), ids[:, 1:]
        loss = F.cross_entropy(model(inputs).flatten(0, 1), targets.flatten(), ignore_index=-1)
        opt.zero_grad()
        loss.backward()
        opt.step()
        schedule.step()
        losses.append(loss.item())
    acc = held_out_accuracy(model)
    print(f"seed {SEED}: {sum(p.numel() for p in model.parameters())} parameters, last loss {losses[-1]:.3f}, held-out accuracy {acc:.3f}")
    suffix = "" if len(sys.argv) < 2 else f"-seed{SEED}"
    torch.save(model.state_dict(), f"weights/lm{suffix}.pt")
    if not suffix:
        torch.save(torch.tensor(losses), "weights/lm-history.pt")
