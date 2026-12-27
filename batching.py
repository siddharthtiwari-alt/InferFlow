"""Bounded FIFO batching, shared between the lab and benchmark."""
import asyncio
from stream_worker import run_stream_worker
from collections import deque
from dataclasses import dataclass, field
import json
from time import perf_counter
from urllib.request import Request
from engine import CONTEXT, payload, consume

MODES = {'Serial':(1,0,False),'Static 4':(4,0,True),
         'Dynamic 2':(2,15,False),'Dynamic 4':(4,15,False),
         'Budget 4':(4,15,False)}


def token_count(engine, question):
    data = dict(content=payload(question,1)['prompt'],parse_special=True,add_special=True)
    req = Request(engine.url+'/tokenize',json.dumps(data).encode(),{'Content-Type':'application/json'})
    with engine.http.open(req,timeout=10) as response:
        return len(json.load(response)['tokens'])


@dataclass
class Job:
    name: str
    question: str
    limit: int
    tokens: int
    arrived: float = field(default_factory=perf_counter)
    started: float = 0
    ended: float = 0
    text: str = ''
    result: dict = field(default_factory=dict)

    @property
    def cost(self):
        return self.tokens+self.limit


def generate(engine,job,emit):
    times = []
    def events():
        for e in engine.stream(payload(job.question,job.limit)):
            if e.get('tokens'):
                times.append(perf_counter())
            yield e
    r = consume(events(),emit)
    r['gaps_ms'] = [1000*(b-a) for a,b in zip(times,times[1:])]
    return r


def pick(queue,free,budget):
    chosen = []
    for j in queue:
        if len(chosen)>=free or j.cost>budget:
            break
        chosen.append(j)
        budget -= j.cost
    return chosen


class Batcher:
    def __init__(self,engine,mode):
        self.engine = engine
        self.mode = mode
        self.width,self.window,self.barrier = MODES[mode]
        self.budget = 180 if mode=='Budget 4' else CONTEXT*self.width
        self.queue = deque()
        self.active = {}
        self.wake = asyncio.Event()
        self.groups = 0

    def submit(self,j):
        if j.cost>min(CONTEXT,self.budget):
            raise ValueError('Request exceeds token budget')
        if len(self.queue)>=32:
            raise asyncio.QueueFull
        self.queue.append(j)
        self.wake.set()

    async def execute(self,j,group):
        loop = asyncio.get_running_loop()
        def append(text):
            j.text += text
        def emit(text):
            loop.call_soon_threadsafe(append,text)
        try:
            r = await run_stream_worker(generate,self.engine,j,emit)
            j.text = r.pop('text')
            j.result = dict(**r,group=group)
        except Exception as exc:
            j.result = dict(error=type(exc).__name__,group=group)
        finally:
            j.ended = perf_counter()
            del self.active[j.name]
            self.wake.set()

    async def drain(self):
        while self.queue or self.active:
            self.wake.clear()
            free = self.width-len(self.active)
            budget = self.budget-sum(j.cost for j in self.active.values())
            chosen = pick(self.queue,free,budget)
            if not chosen or (self.barrier and self.active):
                await self.wake.wait()
                continue
            remaining = chosen[0].arrived+self.window/1000-perf_counter()
            if remaining>0 and len(chosen)<free and len(chosen)==len(self.queue):
                try:
                    await asyncio.wait_for(self.wake.wait(),remaining)
                except asyncio.TimeoutError:
                    pass
                continue
            self.groups += 1
            for j in chosen:
                self.queue.popleft()
                j.started = perf_counter()
                self.active[j.name] = j
                asyncio.create_task(self.execute(j,self.groups))
