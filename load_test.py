"""Real loopback HTTP clients. Starts an isolated server on an OS-selected port."""
import asyncio
import json
import socket
from time import perf_counter
import httpx
import uvicorn
from baseline import question, ROOT
from queue_server import create_app


async def request(client, size, released=None):
    start = perf_counter()
    first = None
    count = 0
    async with client.stream('POST','/stream',json={'prompt':question(size),'limit':32}) as resp:
        resp.raise_for_status()
        async for line in resp.aiter_lines():
            event = json.loads(line)
            if event['event']=='accepted':
                if released:
                    released.set()
            elif event['event']=='token' and event['text'].strip():
                if first is None:
                    first = (perf_counter()-start)*1000
                count += 1
            elif event['event']=='failed':
                raise RuntimeError(event)
    if event['event']!='done' or first is None or count<2:
        raise RuntimeError('Expected completed streaming response')
    return dict(**event,size=size,client_visible_ms=first,client_ms=(perf_counter()-start)*1000)


async def trial(client, sizes):
    # Control arrival order without waiting for earlier inference to finish.
    start = perf_counter()
    pending = []
    for size in sizes:
        admitted = asyncio.Event()
        task = asyncio.create_task(request(client,size,admitted))
        pending.append(task)
        gate = asyncio.create_task(admitted.wait())
        await asyncio.wait([task,gate],return_when=asyncio.FIRST_COMPLETED)
        if not admitted.is_set():
            gate.cancel()
            await task
            raise RuntimeError('No admission event')
    results = await asyncio.gather(*pending)
    seconds = perf_counter()-start
    return dict(rows=results,seconds=seconds,tokens_s=sum(r['output_tokens'] for r in results)/seconds)


def report():
    data = (ROOT/'data/queue_server-results.json').read_text(encoding='utf8')
    page = (ROOT/'templates/live.html').read_text(encoding='utf-8-sig')
    (ROOT/'queue-report.html').write_text(page.replace('/*DATA*/null',data.replace('<',r'\u003c')),encoding='utf8')


async def main():
    config = uvicorn.Config(create_app(),log_level='warning',access_log=False)
    api = uvicorn.Server(config)
    with socket.socket() as sock:
        sock.bind(('127.0.0.1',0))
        url = 'http://127.0.0.1:'+str(sock.getsockname()[1])
        task = asyncio.create_task(api.serve(sockets=[sock]))
        try:
            while not api.started:
                if task.done():
                    await task
                    raise RuntimeError('Could not start local API.')
                await asyncio.sleep(.1)
            async with httpx.AsyncClient(base_url=url,timeout=120,trust_env=False) as client:
                warm = await client.post('/generate',json=dict(prompt='Count to ten.',limit=16))
                warm.raise_for_status()
                trials = {}
                for name,sizes in [('Solo',['Short']),('Three',['Short']*3),
                                   ('Five',['Short']*5),('Long first',['Long','Short','Short']),
                                   ('Long last',['Short','Short','Long'])]:
                    result = await trial(client,sizes)
                    trials[name] = result
                    print(name,round(result['tokens_s'],2),'tok/s',flush=True)
                data = dict(trials=trials,summary=(await client.get('/status')).json())
                del data['summary']['recent']
                (ROOT/'data/queue_server-results.json').write_text(json.dumps(data,indent=2),encoding='utf8')
        finally:
            api.should_exit = True
            await task


if __name__=='__main__':
    asyncio.run(main())
    report()
