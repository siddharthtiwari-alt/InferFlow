"""Local live lab. Only the fixed public benchmark can be run."""
import asyncio
import ctypes
import json
import sys
from contextlib import asynccontextmanager
from threading import Lock
from time import perf_counter
from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import HTMLResponse
from starlette.middleware.trustedhost import TrustedHostMiddleware
from routing import ROOT, PROMPTS, POLICIES, engines, run, metrics

lock = Lock()
state = dict(phase='Ready', rows=[], samples=[])
task = None
previous = None


def machine():
    global previous
    if sys.platform != 'win32':
        return None,None
    idle,kernel,user = [ctypes.c_uint64() for _ in range(3)]
    api = ctypes.windll.kernel32
    if not api.GetSystemTimes(ctypes.byref(idle),ctypes.byref(kernel),ctypes.byref(user)):
        return None,None
    now = (idle.value,kernel.value+user.value)
    cpu = None
    if previous and now[1]>previous[1]:
        cpu = round(100*(1-(now[0]-previous[0])/(now[1]-previous[1])),1)
    previous = now
    memory = (ctypes.c_uint64*8)()
    memory[0] = ctypes.sizeof(memory)
    ram = round(100*(1-memory[2]/memory[1]),1) if api.GlobalMemoryStatusEx(ctypes.byref(memory)) else None
    return cpu,ram


async def sample():
    while True:
        state['samples'] = (state['samples']+[machine()])[-60:]
        await asyncio.sleep(.5)


@asynccontextmanager
async def lifespan(app):
    sampler = asyncio.create_task(sample())
    try:
        yield
    finally:
        if task:
            await task
        sampler.cancel()
        await asyncio.gather(sampler,return_exceptions=True)


app = FastAPI(title='InferFlow Monitor',lifespan=lifespan)
app.add_middleware(TrustedHostMiddleware,allowed_hosts=['localhost','127.0.0.1','testserver'])


def render(live=False):
    data = dict(live=live,prompts=PROMPTS,runs=json.loads((ROOT/'data/routing-results.json').read_text()))
    data['runs'].extend(dict(r,control=True) for r in json.loads((ROOT/'data/controls.json').read_text()))
    return (ROOT/'templates/monitor.html').read_text(encoding='utf-8-sig').replace(
        '__DATA__',json.dumps(data).replace('<',r'\u003c'))


@app.get('/', response_class=HTMLResponse)
async def home():
    return render(True)


def execute(policy,clients):
    def update(i,delta):
        with lock:
            if 'chunk' in delta:
                state['rows'][i]['text'] += delta['chunk']
            else:
                state['rows'][i].update(delta)
    try:
        with engines() as backends:
            with lock:
                state.update(phase='Running',start=perf_counter())
            result = run(backends,policy,clients,update)
        with lock:
            state.update(phase='Finished',stats=result['stats'])
    except Exception as exc:
        with lock:
            state.update(phase='Failed',message=type(exc).__name__+' · check the local runtime and logs')


@app.post('/run')
async def launch(request:Request,policy:str,clients:int):
    global task
    if request.headers.get('x-inferflow')!='run' or policy not in POLICIES or clients not in (1,2,4):
        raise HTTPException(400,'Select a supported run')
    if task and not task.done():
        raise HTTPException(409,'Run in progress')
    state.update(phase='Warming up',policy=policy,clients=clients,stats=None,message='',
                 rows=[dict(index=i,state='Queued') for i in range(len(PROMPTS))])
    task = asyncio.create_task(asyncio.to_thread(execute,policy,clients))
    return {'started':True}


@app.get('/status')
async def status():
    with lock:
        rows = [r.copy() for r in state['rows']]
        data = dict(state,rows=rows)
        if data['phase']=='Running':
            data['stats'] = metrics([r for r in rows if r['state'] in ('Failed','Done')],
                                    perf_counter()-data['start'])
        return data


if __name__=='__main__':
    (ROOT/'routing-report.html').write_text(render(),encoding='utf-8')
