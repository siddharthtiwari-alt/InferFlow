"""Finite token-step workloads. Each tick is a simulated cost unit."""
from dataclasses import dataclass
from statistics import mean
from paged import Pool
from scheduling import Ticket, select

POLICIES = ('Static', 'Reserved', 'Elastic', 'Priority')


@dataclass(frozen=True)
class Request:
    name: str
    arrival: int
    prompt: int
    limit: int
    output: int
    priority: int = 0


def blocks(tokens):
    return (tokens+7)//8


def append(pool, n, token):
    pos = pool.seqs[n].length
    pool.append(n, (token % 11, pos % 5), (token % 7, pos % 13))


def simulate(requests, policy, capacity, width=4):
    if policy not in POLICIES or min(capacity, width) < 1:
        raise ValueError('Invalid configuration')
    jobs, rejected = {}, []
    for r in requests:
        if (r.name in jobs or r.name in rejected or r.arrival < 0 or
                not 0 < r.output <= r.limit or r.prompt < 1):
            raise ValueError('Invalid request or duplicate name')
        if blocks(r.prompt+r.limit) > capacity:
            rejected.append(r.name)
        else:
            jobs[r.name] = r

    pool = Pool(capacity, 8)
    waiting, active, frames = [], [], []
    outputs = {n: [] for n in jobs}
    first, end = {}, {}
    time = pauses = replay = 0
    reserved = policy in ('Static', 'Reserved')

    def demand(n):
        r = jobs[n]
        return blocks(r.prompt + (r.limit if reserved else len(outputs[n])+1))

    def rank(n):
        return jobs[n].priority if policy == 'Priority' else 0

    def choose(names):
        tickets = [Ticket(jobs[n].arrival, jobs[n].limit, rank(n), jobs[n].prompt)
                   for n in names]
        return names[select('Priority' if policy == 'Priority' else 'FIFO', tickets, time)[0]]

    while len(end) < len(jobs):
        if not active and not waiting:
            time = max(time, min(r.arrival for n,r in jobs.items() if n not in end))
        start = time
        events, paused = [], []
        for n,r in jobs.items():
            if r.arrival <= start and n not in end and n not in active and n not in waiting:
                waiting.append(n)
        barrier = policy == 'Static' and bool(active)

        def pause(n, reason):
            active.remove(n)
            pool.release(n)
            paused.append(n)
            events.append('Pause '+n+' · '+reason)

        def victim(names):
            return min(reversed(names), key=lambda v: (rank(v), -jobs[v].arrival))

        # Reserve the next decode step before admitting new jobs.
        while sum(map(demand, active)) > capacity:
            pause(victim(active), 'KV growth')

        while waiting and not barrier:
            n = choose(waiting)
            # Plan evictions first. Never evict unless the candidate can start.
            keep, victims = active.copy(), []
            def fits():
                return len(keep) < width and sum(map(demand, keep))+demand(n) <= capacity
            while not fits():
                lower = [v for v in keep if rank(v) < rank(n)]
                if not lower:
                    break
                v = victim(lower)
                keep.remove(v)
                victims.append(v)
            if not fits():
                break
            for v in victims:
                pause(v, 'priority for '+n)
            waiting.remove(n)
            active.append(n)
            pool.create(n)
            r = jobs[n]
            for pos in range(r.prompt):
                append(pool, n, (pos+sum(map(ord, n))) % 23)
            for token in outputs[n]:
                append(pool, n, token)
            work = r.prompt + len(outputs[n])
            time += (work+15)//16
            if outputs[n]:
                replay += work
                events.append(f'Resume {n} · rebuild {work} KV positions')
            else:
                events.append(f'Admit {n} · prefill {work}')

        waiting.extend(paused)
        pauses += len(paused)
        if not active:
            raise RuntimeError('No decode progress')
        time += 1
        for n in active:
            x, y = pool.attend(n, [1, -1])
            token = round(100*x + 7*y) % 97
            append(pool, n, token)
            outputs[n].append(token)
            first.setdefault(n, time)
        owners = ['']*capacity
        for n in active:
            for page in pool.seqs[n].table:
                owners[page] = n
        batch = active.copy()
        budget = sum(blocks(jobs[n].prompt+jobs[n].limit) if reserved else
                     len(pool.seqs[n].table) for n in batch)
        for n in batch:
            if len(outputs[n]) == jobs[n].output:
                end[n] = time
                active.remove(n)
                pool.release(n)
                events.append('Finish '+n)
        frames.append(dict(start=start, time=time, batch=batch, waiting=waiting.copy(),
                           owners=owners, budget=budget, events=events, paused=paused,
                           progress=[len(outputs[n]) for n in jobs]))

    if len(pool.free) != capacity:
        raise RuntimeError('Leaked KV blocks')
    ttft = {n:first[n]-jobs[n].arrival for n in jobs}
    latency = {n:end[n]-jobs[n].arrival for n in jobs}
    return dict(policy=policy, capacity=capacity, rejected=rejected, outputs=outputs,
                frames=frames, ticks=time, pauses=pauses, replay=replay, ttft=ttft,
                latency=latency, avg=mean(ttft.values()) if ttft else 0,
                rate=sum(map(len, outputs.values()))/time if time else 0)
