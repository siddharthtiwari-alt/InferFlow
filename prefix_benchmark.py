"""Paired Qwen3 experiments. Each treatment follows the same seed prompt."""
import json
from urllib.request import Request
from engine import ROOT, server, consume, payload

NOTES = """Campus handbook. The library opens at nine on weekdays and closes at six.
The reading room has twenty desks. Students can borrow four books for two weeks.
Return books to the blue desk. Bring your student card for every visit.
The cafe serves tea near the east entrance. The courtyard opens at eight.
The science building has three floors. The music room is on the second floor.
The sports centre is closed on Mondays. The shuttle stops outside the main gate.
"""
BASE = NOTES + "Answer briefly. When does the library open?"
CASES = {
    'Exact repeat': BASE,
    'New ending': NOTES + "Answer briefly. Where should I return books?",
    'Early edit': BASE.replace('Campus', 'University'),
    'Other topic': 'What is the capital of Japan?'
}


def ids(engine, question):
    body = dict(content=payload(question, 1)['prompt'], parse_special=True, add_special=True)
    req = Request(engine.url+'/tokenize', json.dumps(body).encode(),
                  {'Content-Type': 'application/json'})
    with engine.http.open(req, timeout=10) as response:
        return json.load(response)['tokens']


def common(a, b):
    return next((i for i, (x, y) in enumerate(zip(a, b)) if x != y), min(len(a), len(b)))


def run(engine, question, reuse, length):
    data = payload(question, 12)
    data['cache_prompt'] = reuse
    timings = {}

    def stream():
        for event in engine.stream(data):
            if event.get('stop'):
                timings.update(event['timings'])
            yield event

    result = consume(stream())
    result['fresh'] = timings['prompt_n']
    if result['cache_tokens'] + result['fresh'] != length or (not reuse and result['cache_tokens']):
        raise RuntimeError('Unexpected prompt accounting. Check llama.cpp version.')
    return result


def pair(engine, case, reverse=False):
    question = CASES[case]
    seed, target = ids(engine, BASE), ids(engine, question)
    match = common(seed, target)
    if not reverse:
        off = run(engine, question, False, len(target))
    prime = run(engine, BASE, False, len(seed))
    on = run(engine, question, True, len(target))
    if reverse:
        off = run(engine, question, False, len(target))
    if on['cache_tokens'] > match:
        raise RuntimeError('Reuse exceeds the known common prefix.')
    return dict(case=case, question=question, match=match, length=len(target),
                first='on' if reverse else 'off', prime=prime, off=off, on=on)


def measure():
    rows = []
    with server(cache_lab=True) as engine:
        engine.generate('Say hi.', 4)
        for i in range(4):
            names = list(CASES)
            for name in names[i:]+names[:i]:
                row = pair(engine, name, bool(i % 2))
                rows.append(row)
                print(i+1, name, row['on']['cache_tokens'], row['length'],
                      round(row['off']['ttft_ms']), round(row['on']['ttft_ms']), flush=True)
    (ROOT/'data/prefix_benchmark-results.json').write_text(json.dumps(rows, indent=2), encoding='utf-8')


if __name__ == '__main__':
    measure()
