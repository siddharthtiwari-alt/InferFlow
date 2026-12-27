"""Paired Qwen3 bursts. No HTTP client or network delay in these measurements."""
import argparse
import asyncio
import json
from time import perf_counter
from baseline import question
from queue_server import Query, Scheduler
from engine import ROOT, server
from scheduling import POLICIES, ticket

BURST = [('A','Medium',32,0),('B','Short',24,2),('C','Medium',8,1),
         ('D','Short',12,0),('E','Short',16,1)]


def admit_burst(scheduler):
    return {label:scheduler.submit(Query(prompt=question(size),limit=limit,priority=priority))
            for label,size,limit,priority in BURST}


def lab(policy, factory=server):
    from fastapi import HTTPException
    from queue_server import create_app
    app = create_app(factory,policy)

    @app.post('/demo')
    async def demo():
        scheduler = app.state.scheduler
        if scheduler.active or scheduler.pending.qsize():
            raise HTTPException(409,'Wait for the current queue to drain.')
        jobs = admit_burst(scheduler)
        return {j.id:label for label,j in jobs.items()}

    return app


async def trial(engine,policy):
    scheduler = Scheduler(engine,policy=policy)
    start = perf_counter()
    jobs = admit_burst(scheduler)
    worker = asyncio.create_task(scheduler.work())
    try:
        await scheduler.pending.join()
        end = perf_counter()
    finally:
        worker.cancel()
        await asyncio.gather(worker,return_exceptions=True)
    if scheduler.failed:
        raise RuntimeError('Inference failed. Check server.log')
    rows = [dict(label=k,priority=j.query.priority,limit=j.query.limit,
                 prompt_est=ticket(j).prompt_est,predicted_ms=ticket(j).cost,**j.result) for k,j in jobs.items()]
    rows.sort(key=lambda r:jobs[r['label']].started)
    print(policy,''.join(r['label'] for r in rows),round(end-start,2),flush=True)
    return dict(policy=policy,rows=rows,seconds=end-start)


async def measure():
    trials = []
    with server() as engine:
        engine.generate('Count to ten.',16)
        for order in (POLICIES,POLICIES[::-1]):
            for policy in order:
                trials.append(await trial(engine,policy))
    path = ROOT/'data/policy_benchmark-real.json'
    path.with_suffix('.tmp').write_text(json.dumps(trials,indent=2),encoding='utf8')
    path.with_suffix('.tmp').replace(path)


if __name__=='__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--measure', action='store_true')
    parser.add_argument('--serve',choices=POLICIES)
    args = parser.parse_args()
    if args.serve:
        import uvicorn
        uvicorn.run(lab(args.serve),host='127.0.0.1',port=8093,access_log=False)
    else:
        if args.measure:
            asyncio.run(measure())
        from simulation import report
        report()
