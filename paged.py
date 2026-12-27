"""Single-threaded, fixed-capacity KV pool. One (key, value) pair per slot."""
from dataclasses import dataclass, field
from math import exp, sqrt
from attention import dot


@dataclass
class Sequence:
    table: list[int] = field(default_factory=list)
    length: int = 0


class Pool:
    def __init__(self, blocks, size, width=2):
        if min(blocks, size, width) < 1:
            raise ValueError('Positive dimensions required')
        self.size, self.width = size, width
        self.pages = [[None]*size for _ in range(blocks)]
        self.refs = [0]*blocks
        self.free = list(reversed(range(blocks)))
        self.seqs = {}

    def create(self, name):
        if name in self.seqs:
            raise ValueError('Duplicate sequence')
        self.seqs[name] = Sequence()

    def fork(self, source, child):
        parent = self.seqs[source]
        self.create(child)
        self.seqs[child] = Sequence(parent.table.copy(), parent.length)
        for page in parent.table:
            self.refs[page] += 1

    def release(self, name):
        for page in self.seqs.pop(name).table:
            self.refs[page] -= 1
            if not self.refs[page]:
                self.pages[page] = [None]*self.size
                self.free.append(page)

    def _allocate(self):
        if not self.free:
            raise MemoryError('No free KV block')
        page = self.free.pop()
        self.refs[page] = 1
        return page

    def append(self, name, key, value):
        seq = self.seqs[name]
        if len(key) != self.width or len(value) != self.width:
            raise ValueError('Vector width mismatch')
        pair = tuple(key), tuple(value)
        offset = seq.length % self.size
        if offset == 0:
            seq.table.append(self._allocate())
        elif self.refs[seq.table[-1]] > 1:
            # Allocate before changing ownership. A failed append leaves both readers safe.
            old = seq.table[-1]
            new = self._allocate()
            self.pages[new][:offset] = self.pages[old][:offset]
            self.refs[old] -= 1
            seq.table[-1] = new
        self.pages[seq.table[-1]][offset] = pair
        seq.length += 1

    def address(self, name, position):
        seq = self.seqs[name]
        if not 0 <= position < seq.length:
            raise IndexError(position)
        logical, offset = divmod(position, self.size)
        return seq.table[logical], offset

    def read(self, name, position):
        page, offset = self.address(name, position)
        return self.pages[page][offset]

    def attend(self, name, query):
        """Last-position causal attention using a running softmax over mapped pages."""
        seq = self.seqs[name]
        if not seq.length or len(query) != self.width:
            raise ValueError('Need a nonempty sequence and a valid query')
        peak, mass = float('-inf'), 0.0
        acc = [0.0]*self.width
        for logical, page in enumerate(seq.table):
            count = min(self.size, seq.length - logical*self.size)
            for offset in range(count):
                k, v = self.pages[page][offset]
                score = dot(query, k)/sqrt(self.width)
                new_peak = max(peak, score)
                scale, weight = exp(peak-new_peak), exp(score-new_peak)
                mass = mass*scale + weight
                for j in range(self.width):
                    acc[j] = acc[j]*scale + weight*v[j]
                peak = new_peak
        return [x/mass for x in acc]

    def stats(self):
        logical = sum(s.length for s in self.seqs.values())
        reserved = (len(self.refs)-len(self.free))*self.size
        used = sum(pair is not None for page in self.pages for pair in page)
        return dict(logical=logical, used=used, shared_savings=logical-used,
                    reserved=reserved, slack=reserved-used, free=len(self.free))
