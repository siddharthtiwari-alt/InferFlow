"""Loopback-only batch lab using a fixed set of synthetic requests."""
import asyncio
from contextlib import asynccontextmanager
from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse
from starlette.middleware.trustedhost import TrustedHostMiddleware
from batching import Batcher, Job, MODES, token_count
from batch_benchmark import requests
from engine import ROOT, server
import uvicorn


@asynccontextmanager
async def lifespan(app):
    with server(4) as engine:
        app.state.engine = engine
        app.state.inputs = [(q,n,token_count(engine,q)) for q,n in requests()]
        try:
            yield
        finally:
            if app.state.task:
                await app.state.task


app = FastAPI(title='InferFlow Batch Lab',lifespan=lifespan)
app.add_middleware(TrustedHostMiddleware,allowed_hosts=['localhost','127.0.0.1'])
app.state.task = None
app.state.jobs = []


@app.get('/')
async def page():
    return FileResponse(ROOT/'batching-report.html')


@app.post('/demo/{mode}')
async def demo(mode:str):
    if mode not in MODES:
        raise HTTPException(422,'Unknown policy')
    if app.state.task and not app.state.task.done():
        raise HTTPException(409,'A batch is active')
    batch = Batcher(app.state.engine,mode)
    app.state.jobs = [Job(chr(65+i),q,n,t) for i,(q,n,t) in enumerate(app.state.inputs)]
    for job in app.state.jobs:
        batch.submit(job)
    app.state.task = asyncio.create_task(batch.drain())
    return {'started':mode}


@app.get('/status')
async def status():
    return [dict(name=j.name,text=j.text,cap=j.limit,state=(
        'failed' if 'error' in j.result else 'done' if j.ended else
        'running' if j.started else 'waiting')) for j in app.state.jobs]


if __name__=='__main__':
    uvicorn.run(app,host='127.0.0.1',port=8094,access_log=False)
