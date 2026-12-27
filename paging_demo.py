"""Replay a fragmented pool and size a two-request workload from the prefix benchmark."""
import json
from pathlib import Path
from attention import attend, kv_bytes
from paged import Pool

ROOT = Path(__file__).resolve().parent


def replay():
    pool = Pool(5, 4)
    frames, dense = [], {}

    def add(name, n):
        if name not in dense:
            pool.create(name)
            dense[name] = []
        for _ in range(n):
            i = len(dense[name])
            pair = ((i-2, ord(name)-65), (i+1, ord(name)-64))
            pool.append(name, *pair)
            dense[name].append(pair)

    def release(name):
        pool.release(name)
        del dense[name]

    def record(title, note):
        tables = {}
        for name, history in dense.items():
            query = [1, -1]
            output = pool.attend(name, query)
            reference = attend(query, *zip(*history))[1]
            error = max(abs(x-y) for x, y in zip(output, reference))
            if error > 1e-10:
                raise ArithmeticError('Dense and paged attention disagree')
            seq = pool.seqs[name]
            tables[name] = dict(table=seq.table.copy(), length=seq.length,
                                output=output, reference=reference, error=error)
        frames.append(dict(title=title, note=note, tables=tables, stats=pool.stats(),
                           refs=pool.refs.copy(), counts=[sum(x is not None for x in p)
                                                         for p in pool.pages]))

    add('A', 6)
    record('A needs six slots', 'Two four-slot blocks hold six KV pairs. Two tail slots belong to A.')
    add('B', 4)
    add('C', 4)
    record('Two requests arrive', 'B takes P2 and C takes P3. Only P4 is entirely free.')
    release('B')
    record('A hole opens', 'B finishes. P2 and P4 are free but separated by C. A contiguous eight-slot request would fail without moving data.')
    add('D', 8)
    record('Read across the gap', 'D maps logical blocks 0 and 1 to P2 and P4. Select D and move from token 3 to 4.')
    pool.fork('A', 'E')
    dense['E'] = dense['A'].copy()
    record('Fork A into E', 'E shares both blocks with A. Six extra logical positions need zero new physical slots.')
    try:
        add('E', 1)
    except MemoryError:
        record('Pool full · write deferred', 'E needs a private tail. Neither free tail slot can be written safely under this policy. Both sequences stay intact.')
    else:
        raise AssertionError('Expected a full pool')
    release('C')
    record('C finishes', 'P3 returns to the free list. E can now retry.')
    add('E', 1)
    record('Copy on write', 'E copies the two valid entries of P1 to P3 and appends its own token. A keeps P1. Both still share P0.')
    release('A')
    record('Release A', 'P1 is free. P0 remains alive because E still needs it.')
    release('D')
    release('E')
    record('All blocks returned', 'The free list has all five blocks. No sequence owns a slot.')
    return frames


def sizing(size, prefix, length):
    """Model two overlapping requests using synthetic vectors and measured lengths."""
    blocks = (length+size-1)//size
    pool = Pool(2*blocks, size)
    pool.create('A')
    for i in range(prefix):
        pool.append('A', [i, 0], [0, i])
    pool.fork('A', 'B')
    for n, name in enumerate('AB'):
        for i in range(prefix, length):
            pool.append(name, [i, n], [n, i])
    stats = pool.stats()
    return dict(**stats, size=size, blocks=stats['reserved']//size,
                private=2*blocks*size, mib=kv_bytes(stats['reserved'])/2**20)


def experiment():
    rows = json.loads((ROOT/'data/prefix_benchmark-results.json').read_text(encoding='utf-8-sig'))
    row = next(r for r in rows if r['case']=='New ending')
    length, prefix = row['length'], row['match']
    if row['prime']['input_tokens'] != length:
        raise ValueError('This exercise requires equal prompt lengths')
    return dict(frames=replay(), length=length, prefix=prefix,
                sizes=[sizing(b, prefix, length) for b in range(1, 33)])


if __name__ == '__main__':
    result = experiment()
    raw = json.dumps(result, indent=2)
    (ROOT/'data/paging_demo-results.json').write_text(raw, encoding='utf-8')
    html = (ROOT/'templates/paging.html').read_text(encoding='utf-8-sig').replace('__DATA__', raw)
    (ROOT/'paging-report.html').write_text(html, encoding='utf-8')
    for row in result['sizes']:
        if row['size'] in (4, 8, 16, 32):
            print(row)
