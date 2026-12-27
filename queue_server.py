"""One event loop, one scheduler worker, one Qwen3 slot."""
import asyncio
from stream_worker import run_stream_worker
from collections import deque
from contextlib import asynccontextmanager
from dataclasses import dataclass, field
import json
from time import perf_counter
from uuid import uuid4

from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse, StreamingResponse
from pydantic import BaseModel, Field
from starlette.middleware.trustedhost import TrustedHostMiddleware
from scheduling import DispatchQueue
from engine import ROOT, payload, server


class Query(BaseModel):
    priority: int = Field(default=1, ge=0, le=2, strict=True)
    prompt: str = Field(min_length=1, max_length=4096)
    limit: int = Field(default=64, ge=1, le=256, strict=True)


@dataclass
class Job:
    query: Query
    id: str = field(default_factory=lambda: uuid4().hex)
    arrived: float = field(default_factory=perf_counter)
    events: asyncio.Queue = field(default_factory=asyncio.Queue)
    state: str = 'waiting'
    started: float = 0
    result: dict = field(default_factory=dict)

    def stats(self):
        return dict(id=self.id, state=self.state, **self.result)


class Scheduler:
    def __init__(self, engine, capacity=8, policy="FIFO"):
        self.engine = engine
        self.pending = DispatchQueue(capacity,policy)
        self.recent = deque(maxlen=50)
        self.active = None
        self.completed = self.failed = self.rejected = 0

    def submit(self, query):
        try:
            payload(query.prompt, query.limit)
        except ValueError as exc:
            raise HTTPException(422, str(exc)) from exc
        job = Job(query)
        try:
            self.pending.put_nowait(job)
        except asyncio.QueueFull as exc:
            self.rejected += 1
            raise HTTPException(429, 'Waiting queue full', headers={'Retry-After':'2'}) from exc
        job.events.put_nowait(dict(event='accepted',id=job.id))
        return job

    async def work(self):
        loop = asyncio.get_running_loop()
        while True:
            job = await self.pending.get()
            try:
                job.started = perf_counter()
                self.active = job
                job.state = 'running'
                job.result['wait_ms'] = (job.started-job.arrived)*1000
                job.events.put_nowait(dict(event='start',**job.stats()))

                # Backend runs on a pool thread. Only the event loop touches asyncio queues.
                def emit(fragment, channel=job.events):
                    loop.call_soon_threadsafe(channel.put_nowait,dict(event='token',text=fragment))

                r = await run_stream_worker(self.engine.generate,job.query.prompt,job.query.limit,emit)
                job.result.update({k:r[k] for k in ('input_tokens','output_tokens','stop')})
                job.result['engine_ttft_ms'] = r['ttft_ms']
                job.state = 'done'
                self.completed += 1
            except Exception as exc:
                job.state = 'failed'
                job.result['error'] = type(exc).__name__
                self.failed += 1
            finally:
                end = perf_counter()
                job.result.update(service_ms=(end-job.started)*1000,total_ms=(end-job.arrived)*1000)
                self.recent.appendleft(job.stats())
                job.events.put_nowait(dict(event=job.state,**job.stats()))
                self.active = None
                self.pending.task_done()

    def status(self):
        return dict(policy=self.pending.policy,waiting=self.pending.qsize(),capacity=self.pending.maxsize,
                    active=self.active.id if self.active else None,
                    completed=self.completed,failed=self.failed,rejected=self.rejected,
                    recent=list(self.recent))


async def messages(job):
    while True:
        event = await job.events.get()
        yield event
        if event['event'] in ('done','failed'):
            return


def create_app(factory=server, policy="FIFO"):
    @asynccontextmanager
    async def lifespan(app):
        with factory() as engine:
            app.state.scheduler = scheduler = Scheduler(engine,policy=policy)
            worker = asyncio.create_task(scheduler.work())
            try:
                yield
            finally:
                await scheduler.pending.join()
                worker.cancel()
                await asyncio.gather(worker,return_exceptions=True)

    app = FastAPI(title='InferFlow',lifespan=lifespan)
    app.add_middleware(TrustedHostMiddleware,allowed_hosts=['127.0.0.1','localhost','testserver'])

    @app.get('/')
    async def dashboard():
        return FileResponse(ROOT/'templates/live.html')

    @app.get('/recording')
    async def recording():
        return FileResponse(ROOT/'data/queue_server-results.json',media_type='application/json')

    @app.get('/status')
    async def status():
        return app.state.scheduler.status()

    @app.post('/stream')
    async def stream(query: Query):
        job = app.state.scheduler.submit(query)
        async def lines():
            async for event in messages(job):
                yield json.dumps(event)+'\n'
        return StreamingResponse(lines(),media_type='application/x-ndjson',
                                 headers={'Cache-Control':'no-store','X-Request-ID':job.id})

    @app.post('/generate')
    async def generate(query: Query):
        job = app.state.scheduler.submit(query)
        parts = []
        async for event in messages(job):
            if event['event']=='token':
                parts.append(event['text'])
        if job.state=='failed':
            raise HTTPException(502,job.stats())
        return dict(text=''.join(parts),**job.stats())

    return app


app = create_app()

if __name__ == '__main__':
    import uvicorn
    uvicorn.run(app,host='127.0.0.1',port=8092,access_log=False)
