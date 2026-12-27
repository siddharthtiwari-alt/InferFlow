"""Dispatch from admitted requests only. All times are in seconds."""
import asyncio
from dataclasses import dataclass
from heapq import heapify, heappop
from time import perf_counter

POLICIES = ('FIFO','SJF','Priority','Aging','Token cost','Adaptive')
PROMOTE = 1.5


@dataclass(frozen=True)
class Ticket:
    arrived: float
    limit: int
    priority: int
    prompt_est: int

    @property
    def cost(self):
        return 5*self.prompt_est + 35*self.limit


def ticket(job):
    q = job.query
    return Ticket(job.arrived,q.limit,q.priority,8+(len(q.prompt)+3)//4)


def select(policy, tickets, now):
    """Return a stable index and the rule used at this decision."""
    if policy not in POLICIES or not tickets:
        raise ValueError('Expected known policy and nonempty queue')
    if policy == 'Adaptive':
        if now-min(t.arrived for t in tickets) >= 2*PROMOTE:
            policy = 'FIFO'
        elif any(t.priority==2 for t in tickets):
            policy = 'Priority'
        elif len(tickets)>=2:
            policy = 'Token cost'
        else:
            policy = 'FIFO'

    def rank(t):
        if policy=='SJF':
            return t.limit
        if policy=='Priority':
            return -t.priority
        if policy=='Aging':
            return -min(2,t.priority+int((now-t.arrived)/PROMOTE))
        if policy=='Token cost':
            return t.cost
        return 0

    heap = [(rank(t),t.arrived,i) for i,t in enumerate(tickets)]
    heapify(heap)
    return heappop(heap)[2],policy


class DispatchQueue:
    """One wake-up per accepted job. Rebuild ranks at dequeue for time-dependent policies."""
    def __init__(self,capacity,policy):
        if policy not in POLICIES or capacity<1:
            raise ValueError('Invalid policy or capacity')
        self.policy = policy
        self.maxsize = capacity
        self.jobs = []
        self.ready = asyncio.Queue(maxsize=capacity)

    def put_nowait(self,job):
        self.ready.put_nowait(None)
        self.jobs.append(job)

    async def get(self):
        await self.ready.get()
        i,rule = select(self.policy,[ticket(j) for j in self.jobs],perf_counter())
        job = self.jobs.pop(i)
        job.result['rule'] = rule
        return job

    def qsize(self):
        return len(self.jobs)

    def task_done(self):
        self.ready.task_done()

    async def join(self):
        await self.ready.join()
