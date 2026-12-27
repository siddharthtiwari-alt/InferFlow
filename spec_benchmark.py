"""Native Qwen3 target with local n-gram speculation, three rotated rounds."""
import json
from statistics import median
from engine import ROOT, server, payload, consume

CASES = {
    'Repeat': 'Repeat exactly 20 times: red green blue',
    'Pattern': 'Write 30 lines in this pattern, incrementing the number each time: item 1 is ready, item 2 is ready, item 3 is ready.',
    'Prose': 'Explain why a rainbow appears after rain to a curious child in one detailed paragraph.'
}
MODES = [0, 4, 8]


def measure(engine, name):
    ids, timings = [], {}
    def events():
        for event in engine.stream(payload(CASES[name], 48)):
            ids.extend(event.get('tokens', []))
            if event.get('stop'):
                timings.update(event['timings'])
            yield event
    r = consume(events())
    proposed = timings.get('draft_n', 0)
    accepted = timings.get('draft_n_accepted', 0)
    if r['cache_tokens'] or not 0 <= accepted <= proposed:
        raise RuntimeError('Unexpected runtime counters')
    return dict(r, ids=ids, proposed=proposed, accepted=accepted)


def benchmark():
    rows = []
    for i in range(3):
        for draft in MODES[i:]+MODES[:i]:
            with server(draft=draft) as engine:
                engine.generate('Count to ten.', 8)
                cases = list(CASES)
                for name in cases[i:]+cases[:i]:
                    r = measure(engine, name)
                    rows.append(dict(r, case=name, draft=draft, trial=i+1))
                    print(i+1, draft, name, len(r['ids']), r['accepted'], r['proposed'],
                          round(r['total_ms']), flush=True)
    (ROOT/'data/spec_benchmark-results.json').write_text(json.dumps(rows, indent=2), encoding='utf-8')


def summarize(rows):
    result = []
    for name in CASES:
        base = {r['trial']: r for r in rows if r['case']==name and not r['draft']}
        for d in MODES:
            group = [r for r in rows if r['case']==name and r['draft']==d]
            def match(r):
                b = base[r['trial']]
                return r['ids']==b['ids'] and r['text']==b['text'] and r['stop']==b['stop']
            result.append(dict(case=name, draft=d, matches=sum(map(match, group)),
                               proposed=sum(r['proposed'] for r in group),
                               accepted=sum(r['accepted'] for r in group),
                               **{k:median(r[k] for r in group)
                                  for k in ('ttft_ms','total_ms','decode_ms')}))
    return result


if __name__ == '__main__':
    benchmark()
