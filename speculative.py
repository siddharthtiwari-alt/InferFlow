"""Educational verifiers. Native timing measurements are separate in spec_benchmark.py."""
from math import isclose, isfinite
from random import Random


def lookup(history, n, k):
    """Return up to k tokens after the latest earlier matching suffix."""
    if min(n, k) < 1:
        raise ValueError('Positive lengths required')
    for start in range(len(history)-n-1, -1, -1):
        if history[start:start+n] == history[-n:]:
            return history[start+n:start+n+k]
    return []


def replay(prompt, target, n=3, k=4):
    """Use a recorded greedy completion as an oracle only along its true path."""
    history, trace = list(prompt), []
    i = 0
    while i < len(target):
        draft = lookup(history, n, min(k, len(target)-i))
        hits = 0
        for token in draft:
            if target[i+hits] != token:
                break
            hits += 1
        emitted = target[i:i+hits+1]
        trace.append(dict(position=i, suffix=history[-n:], draft=draft, hits=hits,
                          emitted=emitted))
        history.extend(emitted)
        i += len(emitted)
    return trace


def validate(p):
    if not all(isfinite(x) and x >= 0 for x in p) or not isclose(sum(p), 1, abs_tol=1e-12, rel_tol=0):
        raise ValueError('Expected normalized probabilities')


def draw(p, rng):
    u = rng.random()*sum(p)
    for i, mass in enumerate(p):
        u -= mass
        if u < 0:
            return i
    return max(i for i, x in enumerate(p) if x)


def verify(p, q, candidate, rng):
    """One stochastic step. p is target, q is draft, candidate sampled from q."""
    validate(p)
    validate(q)
    if len(p) != len(q) or not 0 <= candidate < len(q) or q[candidate] == 0:
        raise ValueError('Invalid draft event')
    if rng.random() < min(1, p[candidate]/q[candidate]):
        return candidate, True
    residual = [max(a-b, 0) for a,b in zip(p,q)]
    return draw(residual, rng), False


def sample_demo(trials=20000):
    p, q = [.2,.5,.3], [.6,.3,.1]
    rng = Random(8)
    counts = [0]*len(p)
    hits = 0
    for _ in range(trials):
        token, accepted = verify(p, q, draw(q, rng), rng)
        counts[token] += 1
        hits += accepted
    return dict(p=p, q=q, trials=trials, hits=hits, counts=counts)


if __name__ == '__main__':
    print(sample_demo())
