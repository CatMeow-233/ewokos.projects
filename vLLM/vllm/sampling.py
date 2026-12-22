"""Sampler: penalties + temperature + top-k/top-p over one logits row.

Runs in Python on logits.tolist() (the subset has no sort/topk op);
greedy is a plain argmax.  Per-sequence random.Random(seed + index) keeps
parallel samples reproducible and independent.
"""

import math


def _apply_penalties(scores, seq):
    p = seq.params
    if (p.repetition_penalty == 1.0 and p.presence_penalty == 0.0
            and p.frequency_penalty == 0.0):
        return scores
    counts = {}
    for t in seq.tokens:
        counts[t] = counts.get(t, 0) + 1
    for t, c in counts.items():
        if t >= len(scores):
            continue
        if p.repetition_penalty != 1.0:
            s = scores[t]
            scores[t] = s / p.repetition_penalty if s > 0 \
                else s * p.repetition_penalty
        scores[t] -= p.presence_penalty + p.frequency_penalty * c
    return scores


def sample(logits, seq):
    """logits: 1-D torch tensor [n_vocab]; returns the sampled token id."""
    p = seq.params
    scores = _apply_penalties(logits.tolist(), seq)
    if p.temperature == 0.0:
        return max(range(len(scores)), key=scores.__getitem__)
    scores = [s / p.temperature for s in scores]
    if p.top_k > 0 and p.top_k < len(scores):
        order = sorted(range(len(scores)), key=scores.__getitem__,
                       reverse=True)
        keep = set(order[:p.top_k])
        scores = [s if i in keep else float("-inf")
                  for i, s in enumerate(scores)]
    m = max(scores)
    exps = [math.exp(s - m) if s != float("-inf") else 0.0
            for s in scores]
    total = sum(exps)
    probs = [e / total for e in exps]
    if p.top_p < 1.0:
        order = sorted(range(len(probs)), key=probs.__getitem__,
                       reverse=True)
        cum = 0.0
        keep = []
        for i in order:
            if probs[i] == 0.0:
                break
            keep.append(i)
            cum += probs[i]
            if cum >= p.top_p:
                break
        kept = set(keep)
        probs = [pr if i in kept else 0.0 for i, pr in enumerate(probs)]
        total = sum(probs)
        probs = [pr / total for pr in probs]
    return seq.rng.choices(range(len(probs)), weights=probs)[0]