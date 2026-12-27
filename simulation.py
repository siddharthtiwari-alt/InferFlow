"""Repeatable discrete-event simulation and real-run summaries."""
import json
from math import ceil
from random import Random
from statistics import mean, median
from engine import ROOT
from scheduling import Ticket, POLICIES, select


def workload(seed=317):
    rng = Random(seed)
    arrivals = []
    # Twenty busy windows and quiet gaps. Time units are seconds.
    for wave in range(20):
        for i in range(30):
            prompt = rng.choice([26,26,134,458])
            cap = rng.choice([8,16,32,64])
            priority = rng.choices([0,1,2],[3,5,2])[0]
            predicted = max(1,round(prompt*rng.uniform(.8,1.2)))
            actual = rng.randint(max(1,cap//2),cap)
            seconds = (.005*prompt+.035*actual)*rng.uniform(.9,1.1)
            t = Ticket(wave*60+i*.65,cap,priority,predicted)
            arrivals.append((i+30*wave,t,seconds,actual))
    return arrivals


def simulate(policy, arrivals):
    waiting,rows = [],[]
    cursor,now = 0,0.
    while waiting or cursor<len(arrivals):
        if not waiting:
            now = max(now,arrivals[cursor][1].arrived)
        while cursor<len(arrivals) and arrivals[cursor][1].arrived<=now:
            waiting.append(arrivals[cursor])
            cursor += 1
        index,rule = select(policy,[j[1] for j in waiting],now)
        label,t,seconds,actual = waiting.pop(index)
        wait = now-t.arrived
        rows.append(dict(label=label,wait_ms=1000*wait,service_ms=1000*seconds,
                         total_ms=1000*(wait+seconds),priority=t.priority,
                         output_tokens=actual,rule=rule))
        now += seconds
    return dict(policy=policy,rows=rows,seconds=now-arrivals[0][1].arrived)


def percentile(values, p):
    return sorted(values)[ceil(len(values)*p/100)-1]


def scores(trials):
    result = {}
    for policy in POLICIES:
        runs = [t for t in trials if t['policy']==policy]
        rows = [r for t in runs for r in t['rows']]
        lat = [r['total_ms'] for r in rows]
        result[policy] = dict(n=len(rows),mean=mean(lat),wait=mean(r['wait_ms'] for r in rows),
            worst=max(r['wait_ms'] for r in rows),
            urgent=mean(r['total_ms'] for r in rows if r['priority']==2),
            rate=sum(r['output_tokens'] for r in rows)/sum(t['seconds'] for t in runs),
            **{'p'+str(p):percentile(lat,p) for p in (50,95,99)})
    return result


def normalized(real):
    # Same five jobs at time zero, with per-job median service from all 12 bursts.
    arrivals = []
    for label in sorted({r['label'] for t in real for r in t['rows']}):
        rows = [r for t in real for r in t['rows'] if r['label']==label]
        r = rows[0]
        seconds = median(x['service_ms'] for x in rows)/1000
        ticket = Ticket(0,r['limit'],r['priority'],r['prompt_est'])
        arrivals.append((label,ticket,seconds,r['output_tokens']))
    return [simulate(p,arrivals) for p in POLICIES]


def report():
    real = json.loads((ROOT/'data/policy_benchmark-real.json').read_text(encoding='utf8'))
    arrivals = workload()
    sim = [simulate(p,arrivals) for p in POLICIES]
    fixed = normalized(real)
    data = dict(fixed=scores(fixed),fixed_runs=fixed,real=scores(real),sim=scores(sim),trials=real)
    for k in ['real','fixed','sim']:
        print(k,'mean, wait, urgent, worst wait, P50, P95, P99 (ms), tok/s')
        for name,row in data[k].items():
            print(name,*(round(row[m],2) for m in ('mean','wait','urgent','worst','p50','p95','p99','rate')))
    raw = json.dumps(data,indent=2)
    (ROOT/'data/policy_benchmark-results.json').write_text(raw,encoding='utf8')
    page = ROOT/'templates/policies.html'
    if page.exists():
        html = page.read_text(encoding='utf-8-sig').replace('__DATA__',raw)
        (ROOT/'scheduling-report.html').write_text(html,encoding='utf8')
