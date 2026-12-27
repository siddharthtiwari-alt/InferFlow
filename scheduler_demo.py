import json
from pathlib import Path
from dataclasses import asdict
from continuous import POLICIES, Request, simulate

ROOT = Path(__file__).resolve().parent


def workload():
    recording = json.loads((ROOT/'data/batch_benchmark-results.json').read_text(encoding='utf-8-sig'))
    rows = next(run['rows'] for run in recording if run['mode']=='Serial')
    arrivals = [0,0,0,0,12,15,20,25]
    return [Request(r['name'], t, r['input_tokens'], r['limit'], r['output_tokens'],
                    2 if r['name']=='E' else 0) for r,t in zip(rows, arrivals, strict=True)]


def experiment():
    jobs = workload()
    reference = simulate(jobs, 'Static', 32, width=1)['outputs']
    runs = []
    for cap in (12, 16, 20, 24, 32):
        for policy in POLICIES:
            run = simulate(jobs, policy, cap)
            if run.pop('outputs') != reference:
                raise ArithmeticError('Token mismatch')
            runs.append(run)
    return dict(jobs=[asdict(r) for r in jobs], runs=runs)


if __name__ == '__main__':
    data = experiment()
    raw = json.dumps(data, separators=(',', ':'))
    (ROOT/'data/scheduler_demo-results.json').write_text(raw, encoding='utf-8')
    html = (ROOT/'templates/preemption.html').read_text(encoding='utf-8-sig').replace('__DATA__', raw)
    (ROOT/'preemption-report.html').write_text(html, encoding='utf-8')
    for r in data['runs']:
        print(r['capacity'], r['policy'], r['ticks'], r['pauses'], r['replay'])
