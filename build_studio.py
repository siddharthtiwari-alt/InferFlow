"""Build an offline overview using only the standard library."""
import json
from statistics import mean, median
from engine import ROOT
from spec_benchmark import summarize

FILES = ['baseline-report.html', 'queue-report.html', 'scheduling-report.html', 'batching-report.html', 'prefix-report.html', 'paging-report.html', 'preemption-report.html', 'speculation-report.html', 'routing-report.html']


def read(name):
    return json.loads((ROOT/name).read_text(encoding='utf-8-sig'))


def evidence():
    base = read('data/baseline.json')
    queue = read('data/queue_server-results.json')['trials']
    schedules = read('data/policy_benchmark-real.json')
    batches = read('data/batch_benchmark-results.json')
    cache = read('data/prefix_benchmark-results.json')
    memory = read('data/paging_demo-results.json')['sizes']
    simulation = read('data/scheduler_demo-results.json')['runs']
    spec = summarize(read('data/spec_benchmark-results.json'))
    stress = read('data/routing-results.json')
    controls = read('data/controls.json')
    adaptive = next(r for r in stress if r['policy']=='Adaptive' and r['clients']==4)
    comparisons = matches = 0
    for run in stress+controls:
        if run in controls:
            ref = adaptive
            if [r['backend'] for r in run['rows']] != [r['draft'] for r in ref['rows']]:
                raise ValueError('Stale controls. Run controls.py again.')
        elif run['policy']=='Ordinary':
            continue
        else:
            ref = next(r for r in stress if r['clients']==run['clients'] and r['policy']=='Ordinary')
        for a,b in zip(run['rows'],ref['rows'],strict=True):
            comparisons += 1
            matches += 'error' not in a and 'error' not in b and all(
                a[k]==b[k] for k in ('index','ids','text','stop'))

    def group(rows,key,measure):
        return {v:median(measure(r) for r in rows if r[key]==v)
                for v in dict.fromkeys(r[key] for r in rows)}

    def panel(title,kind,unit,values,note):
        return dict(title=title,kind=kind,unit=unit,values=values,note=note)

    panels = [
        panel('Baseline','Measured','ms', group(base['rows'],'size',lambda r:r['ttft_ms']),
              'Median time to first token by prompt size. Loading the model is excluded.'),
        panel('Request queue','Measured','tok/s',{k:v['tokens_s'] for k,v in queue.items()},
              'Aggregate throughput through a single inference slot. The order of long and short jobs affects waiting time.'),
        panel('Scheduling','Measured','ms',group(schedules,'policy',lambda r:mean(j['wait_ms'] for j in r['rows'])),
              'Median of two measured mean queue waits per policy. The detailed lab also includes simulations.'),
        panel('Batching','Measured','tok/s',group(batches,'mode',lambda r:sum(j['output_tokens'] for j in r['rows'])/r['seconds']),
              'Median throughput for eight requests. A full batch can improve throughput while delaying individual requests.'),
        panel('Prefix reuse','Measured','ms',
              {case+' · '+k:median(r[k]['ttft_ms'] for r in cache if r['case']==case)
               for case in ('Exact repeat','New ending') for k in ('off','on')},
              'Median first-token delay. The seed request is separate. Ordinary generation KV caching stays enabled.'),
        panel('Paged attention','Projection','MiB',
              {str(r['size'])+' slots / block':r['mib'] for r in memory if r['size'] in (4,8,16,32)},
              'Two prompts share a prefix. KV capacity excludes model weights, metadata and process memory.'),
        panel('Preemption','Simulation','ticks',
              {r['policy']:r['ticks'] for r in simulation if r['capacity']==20},
              'Completion time for a 20-block pool. Simulated ticks are independent of hardware speed.'),
        panel('Speculation','Measured','ms',
              {r['case']+' · '+('Draft 8' if r['draft'] else 'Ordinary'):r['total_ms']
               for r in spec if r['draft'] in (0,8)},
              'Median total time over three trials. A longer draft helps repeated text and costs time on changing numbers.'),
        panel('Adaptive routing','Measured','tok/s',
              {r['policy']+suffix:r['stats']['tps'] for series,suffix in [(stress,''),(controls,' · split')]
               for r in series if r['clients']==4},
              'Four clients. Split controls reuse the adaptive two-process placement. The small observed gap cannot establish a routing advantage.')]
    return dict(panels=panels,files=FILES,matches=matches,comparisons=comparisons,
                requests=sum(len(r['rows']) for r in stress+controls),
                failures=sum(r['stats']['failed'] for r in stress+controls))


def build():
    raw = json.dumps(evidence()).replace('<',r'\u003c')
    page = (ROOT/'templates/studio.html').read_text(encoding='utf-8-sig').replace('__DATA__',raw)
    (ROOT/'index.html').write_text(page,encoding='utf-8',newline='\n')


if __name__=='__main__':
    build()
