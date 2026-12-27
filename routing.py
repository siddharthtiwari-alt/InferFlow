"""Request-level routing and bounded CPU load tests."""
import json
import math
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from threading import Lock
from time import perf_counter
from engine import ROOT, server, payload, consume

POLICIES = ('Ordinary', 'Draft 4', 'Adaptive')
PROMPTS = [
    'Repeat exactly 25 times: moon sun star',
    'List 25 numbered rows in order: row 1 complete, row 2 complete, row 3 complete.',
    'Explain how a bicycle stays upright in simple language.',
    'Repeat exactly 25 times: mango apple pear',
    'List 25 numbered rows in order: box 1 open, box 2 open, box 3 open.',
    'Explain why leaves change color in autumn.',
    'Repeat exactly 25 times: north east west',
    'List 25 numbered rows in order: file 1 saved, file 2 saved, file 3 saved.',
    'Describe how a refrigerator cools food.',
    'Repeat exactly 25 times: copper silver gold',
    'List 25 numbered rows in order: job 1 done, job 2 done, job 3 done.',
    'Explain why the ocean looks blue to a child.'
]


def family(prompt):
    text = prompt.lower()
    if 'numbered' in text:
        return 'Pattern'
    return 'Repeat' if 'repeat' in text else 'Prose'


class Router:
    """Speculation benchmark priors, then exponential smoothing on completed speculative requests."""
    def __init__(self):
        rows = json.loads((ROOT/'data/spec_benchmark-results.json').read_text(encoding='utf-8'))
        self.scores, self.seen = {}, {}
        for key in ('Repeat','Pattern','Prose'):
            group = [r for r in rows if r['case']==key and r['draft']==4]
            self.scores[key] = sum(r['accepted'] for r in group)/max(1,sum(r['proposed'] for r in group))
            self.seen[key] = 0
        self.lock = Lock()

    def choose(self, key, policy):
        with self.lock:
            score = self.scores[key]
            self.seen[key] += 1
            if policy != 'Adaptive':
                return (4 if policy=='Draft 4' else 0), 'fixed'
            if score >= .5:
                return 4, f'{score:.0%} estimate'
            if self.seen[key] % 3 == 0:
                return 4, 'probe'
            return 0, f'{score:.0%} estimate'

    def feedback(self, key, accepted, proposed):
        with self.lock:
            self.scores[key] = .4*self.scores[key] + .6*accepted/max(1,proposed)


@contextmanager
def engines(pair=(0,4)):
    with server(2,draft=pair[0],log_name='plain9.log') as plain, server(2,draft=pair[1],log_name='draft9.log') as draft:
        for e in (plain,draft):
            e.generate('Count to ten.', 8)
        yield {0:plain,4:draft}


def percentile(values, p):
    if not 0 < p <= 1:
        raise ValueError('Percentile must be in (0, 1]')
    return sorted(values)[max(0,math.ceil(len(values)*p)-1)] if values else None


def metrics(rows, elapsed):
    ok = [r for r in rows if 'error' not in r]
    gaps = [x for r in ok for x in r['gaps']]
    return dict(done=len(ok), failed=len(rows)-len(ok), seconds=elapsed,
                tps=sum(r['count'] for r in ok)/max(elapsed,1e-9),
                latency=[percentile([r['ms'] for r in ok],p) for p in (.5,.95,.99)],
                ttft=percentile([r['first'] for r in ok],.5),
                gap=percentile(gaps,.5), accepted=sum(r['accepted'] for r in ok),
                proposed=sum(r['proposed'] for r in ok))


def run(backends, policy, clients, update=lambda *args: None, prompts=PROMPTS, placement=None):
    if policy not in POLICIES or clients not in (1,2,4):
        raise ValueError('Unsupported run')
    router = Router()
    start = perf_counter()
    def worker(item):
        i, prompt = item
        key = family(prompt)
        draft, reason = router.choose(key, policy)
        route = placement[i] if placement is not None else draft
        row = dict(index=i, backend=route, family=key, draft=draft, reason=reason)
        ids, stamps, timing = [], [], {}
        update(i, dict(row,state='Running',text=''))
        def stream():
            for event in backends[route].stream(payload(prompt,32)):
                if event.get('tokens'):
                    ids.extend(event['tokens'])
                    stamps.append(perf_counter())
                if event.get('stop'):
                    timing.update(event['timings'])
                yield event
        try:
            result = consume(stream(), lambda chunk: update(i,dict(chunk=chunk)))
            a,b = timing.get('draft_n_accepted',0),timing.get('draft_n',0)
            if result['cache_tokens'] or not 0 <= a <= b or (not draft and b):
                raise ValueError('Unexpected runtime counters')
            if draft:
                router.feedback(key,a,b)
            row.update(state='Done',ids=ids,text=result['text'],stop=result['stop'],
                       accepted=a,proposed=b,count=len(ids),first=result['ttft_ms'],
                       ms=result['total_ms'],gaps=[(y-x)*1000 for x,y in zip(stamps,stamps[1:])])
        except Exception as exc:
            row.update(state='Failed',error=type(exc).__name__)
        update(i,row)
        return row
    with ThreadPoolExecutor(max_workers=clients) as executor:
        rows = list(executor.map(worker,enumerate(prompts)))
    return dict(policy=policy,clients=clients,rows=rows,stats=metrics(rows,perf_counter()-start))


def stress():
    runs = []
    with engines() as backends:
        for c,order in [(1,POLICIES),(4,POLICIES[::-1])]:
            for p in order:
                result = run(backends,p,c)
                runs.append(result)
                print(c,p,result['stats'],flush=True)
    for r in runs:
        ref = next(b for b in runs if b['clients']==r['clients'] and b['policy']=='Ordinary')
        r['matches'] = sum('error' not in a and 'error' not in b and
                           all(a[k]==b[k] for k in ('ids','text','stop'))
                           for a,b in zip(r['rows'],ref['rows']))
    (ROOT/'data/routing-results.json').write_text(json.dumps(runs),encoding='utf-8')


if __name__=='__main__':
    stress()
