"""One loopback origin for the recorded labs and the on-demand live monitor."""
from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse, HTMLResponse
from starlette.middleware.trustedhost import TrustedHostMiddleware
from build_studio import ROOT, FILES
from monitor import app as monitor, lifespan

app = FastAPI(title='InferFlow Studio', lifespan=lifespan)
app.add_middleware(TrustedHostMiddleware,allowed_hosts=['localhost','127.0.0.1','testserver'])


@app.get('/',response_class=HTMLResponse)
async def home():
    return (ROOT/'index.html').read_text(encoding='utf-8').replace('data-live="off"','data-live="on"')


app.mount('/monitor', monitor)


@app.get('/{filename}')
async def report(filename: str):
    if filename not in FILES:
        raise HTTPException(404)
    return FileResponse(ROOT/filename)
