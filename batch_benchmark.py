"""Controlled Qwen3 workload. Python controls admission, llama.cpp batches model operations."""
import asyncio
import json
from statistics import mean
from time import perf_counter
from engine import ROOT, server
from batching import Batcher, Job, MODES, token_count


def requests():
    return [('The library opens every morning. '*n +
             f'Write a long numbered list of 25 useful tips for studying topic {i}.',cap)
            for i,(n,cap) in enumerate([(0,32),(1,8),(3,16),(0,24),(4,8),(0,24),(2,16),(0,32)])]


def metrics(engine):
    with engine.http.open(engine.url+'/metrics',timeout=5) as response:
        return {line.split()[0]:float(line.split()[1]) for line in response.read().decode().splitlines()
                if line.startswith('llamacpp:')}


def record(j,start):
    if 'error' in j.result:
        raise RuntimeError(j.result['error'])
    wait = (j.started-j.arrived)*1000
    return dict(name=j.name,offset_ms=(j.started-start)*1000,wait_ms=wait,
                latency_ms=(j.ended-j.arrived)*1000,first_ms=wait+j.result['ttft_ms'],
                service_ms=(j.ended-j.started)*1000,limit=j.limit,**j.result)


async def trial(engine,mode,inputs):
    batch = Batcher(engine,mode)
    before = metrics(engine)
    start = perf_counter()
    jobs = [Job(chr(65+i),q,n,t,start) for i,(q,n,t) in enumerate(inputs)]
    for job in jobs:
        batch.submit(job)
    await batch.drain()
    elapsed = perf_counter()-start
    after = metrics(engine)
    rows = [record(j,start) for j in jobs]
    calls = after['llamacpp:n_decode_total']-before['llamacpp:n_decode_total']
    print(mode,round(elapsed,3),'s',sum(r['output_tokens'] for r in rows),'tokens',calls,'backend calls',flush=True)
    return dict(mode=mode,rows=rows,seconds=elapsed,calls=calls)


async def measure():
    results = []
    with server(4) as e:
        inputs = [(q,n,token_count(e,q)) for q,n in requests()]
        e.generate('Count up to 10',10)
        for order in (list(MODES),list(reversed(MODES))):
            for mode in order:
                results.append(await trial(e,mode,inputs))
    path = ROOT/'data/batch_benchmark-results.json'
    path.with_suffix('.tmp').write_text(json.dumps(results,indent=2),encoding='utf8')
    path.with_suffix('.tmp').replace(path)


def report():
    results = json.loads((ROOT/'data/batch_benchmark-results.json').read_text(encoding='utf8'))
    for mode in MODES:
        runs = [r for r in results if r['mode']==mode]
        rows = [j for r in runs for j in r['rows']]
        rate = sum(j['output_tokens'] for j in rows)/sum(r['seconds'] for r in runs)
        print(mode,round(rate,2),*(round(mean(j[k] for j in rows),1)
              for k in ['first_ms','latency_ms','wait_ms']),
              round(mean(g for j in rows for g in j['gaps_ms']),2))
    html = ROOT/'templates/batch.html'
    if html.exists():
        page = html.read_text(encoding='utf-8-sig').replace('__RUNS__',json.dumps(results))
        (ROOT/'batching-report.html').write_text(page,encoding='utf8')


if __name__=='__main__':
    import sys
    if '--measure' in sys.argv:
        asyncio.run(measure())
    report()
