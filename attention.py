"""One causal attention head, tiny fixed projections and no positional encoding."""
from math import exp, sqrt


def dot(a, b):
    return sum(x*y for x, y in zip(a, b, strict=True))


def project(x, matrix):
    return [dot(x, col) for col in zip(*matrix)]


def attend(q, keys, values):
    scores = [dot(q, k)/sqrt(len(q)) for k in keys]
    peak = max(scores)
    numerators = [exp(s-peak) for s in scores]
    weights = [v/sum(numerators) for v in numerators]
    return weights, [dot(weights, col) for col in zip(*values)]


WQ = [[1, 0], [0, 1]]
WK = [[1, 0], [1, 1]]
WV = [[1, 1], [0, 1]]


class Head:
    def __init__(self):
        self.keys, self.values = [], []

    def step(self, x):
        self.keys.append(project(x, WK))
        self.values.append(project(x, WV))
        return attend(project(x, WQ), self.keys, self.values)


def demo():
    head = Head()
    vectors = [[1, 0], [0, 1], [1, 1], [2, -1]]
    trace = []
    for i, x in enumerate(vectors, 1):
        weights, output = head.step(x)
        prefix = vectors[:i]
        reference = attend(project(x, WQ), [project(t, WK) for t in prefix],
                           [project(t, WV) for t in prefix])
        if (weights, output) != reference:
            raise ArithmeticError('Cached attention diverged')
        trace.append(dict(x=x, k=head.keys[-1], v=head.values[-1],
                          weights=weights, output=output))
    return trace


def kv_bytes(tokens, layers=28, kv_heads=8, width=128, element_bytes=2):
    return 2 * tokens * layers * kv_heads * width * element_bytes


if __name__ == '__main__':
    for row in demo():
        print(row)
    print(kv_bytes(2048)//2**20, 'MiB')
