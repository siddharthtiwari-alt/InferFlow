import random
import unittest
from attention import attend
from paging_demo import experiment
from paged import Pool


class PagingTests(unittest.TestCase):
    def test_gap(self):
        pool = Pool(3, 2)
        for name in 'ABC':
            pool.create(name)
            pool.append(name, [1, 2], [3, 4])
        pool.release('C')
        pool.release('A')
        pool.create('D')
        for i in range(3):
            pool.append('D', [i, 2], [3, 4])
        self.assertEqual(pool.address('D', 2), (2, 0))
        self.assertEqual(pool.read('D', 1)[0], (1, 2))
        for i in (-1, 3):
            with self.assertRaises(IndexError):
                pool.read('D', i)

    def test_shared_tail_oom(self):
        pool = Pool(2, 4)
        for name in 'AB':
            pool.create(name)
            pool.append(name, [0, 0], [0, 1])
        pool.fork('A', 'C')
        before = pool.stats()
        with self.assertRaises(MemoryError):
            pool.append('C', [1, 1], [2, 2])
        self.assertEqual(pool.stats(), before)
        self.assertEqual(pool.refs, [2, 1])
        pool.release('B')
        pool.append('C', [1, 1], [2, 2])
        self.assertEqual(pool.refs, [1, 1])
        self.assertEqual(pool.read('C', 0), pool.read('A', 0))
        pool.append('A', [3, 3], [4, 4])
        self.assertEqual(pool.read('C', 1)[1], (2, 2))

    def test_boundary(self):
        pool = Pool(2, 1)
        pool.create('A')
        pool.append('A', [1, 2], [3, 4])
        pool.fork('A', 'B')
        pool.append('A', [3, 4], [5, 6])
        self.assertEqual(pool.refs, [2, 1])
        with self.assertRaises(MemoryError):
            pool.append('B', [1, 2], [3, 4])
        pool.release('A')
        self.assertEqual(pool.attend('B', [1, 1]), [3, 4])
        pool.release('B')
        self.assertEqual(len(set(pool.free)), 2)

    def test_stability(self):
        pool = Pool(2, 1)
        pool.create('A')
        for sign in (-1, 1):
            pool.append('A', [sign*1000, 0], [0, sign])
        self.assertEqual(pool.attend('A', [100, 0]), [0, 1])

    def test_invalid(self):
        with self.assertRaises(ValueError):
            Pool(0, 2)
        p = Pool(1, 1)
        p.create('x')
        with self.assertRaises(ValueError):
            p.attend('x', [1, 1])
        with self.assertRaises(ValueError):
            p.fork('x', 'x')
        with self.assertRaises(ValueError):
            p.append('x', [1], [2])
        self.assertEqual(p.free, [0])

    def test_randomized(self):
        rng = random.Random(615)
        def vector():
            return [rng.uniform(-4, 4) for _ in range(4)]
        for size in (1, 2, 4, 7, 16):
            p = Pool(9, size, width=4)
            history = {}
            for step in range(300):
                if not history:
                    p.create(-1)
                    history[-1] = []
                name = rng.choice(list(history))
                op = rng.random()
                if op < .2:
                    p.fork(name, step)
                    history[step] = history[name].copy()
                elif op < .4:
                    p.release(name)
                    del history[name]
                else:
                    pair = vector(), vector()
                    try:
                        p.append(name, *pair)
                    except MemoryError:
                        self.assertFalse(p.free)
                    else:
                        history[name].append(pair)
                refs = [0]*9
                for n, pairs in history.items():
                    self.assertEqual(p.seqs[n].length, len(pairs))
                    for page in p.seqs[n].table:
                        refs[page] += 1
                    if pairs:
                        q = vector()
                        expected = attend(q, *zip(*pairs))[1]
                        for a, b in zip(expected, p.attend(n, q)):
                            self.assertAlmostEqual(a, b, places=10)
                self.assertEqual(p.refs, refs)
                self.assertCountEqual(p.free, [i for i, count in enumerate(refs) if not count])

    def test_capacity(self):
        result = experiment()
        for r in result['sizes']:
            b = r['size']
            private = 2*((result['length']+b-1)//b)*b
            self.assertEqual(r['reserved'], private-result['prefix']//b*b)
        self.assertEqual(result['frames'][-1]['stats']['free'], 5)
