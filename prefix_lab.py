"""Offline replay and an optional local API for fixed, public prompts."""
import json
from threading import Lock
from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import HTMLResponse
from attention import demo
from prefix_benchmark import ROOT, BASE, CASES, pair, server

app = FastAPI(title='InferFlow Cache Lab')
busy = Lock()


def render():
    data = dict(base=BASE, trace=demo(), rows=json.loads(
        (ROOT/'data/prefix_benchmark-results.json').read_text(encoding='utf-8')))
    return (ROOT/'templates/cache.html').read_text(encoding='utf-8-sig').replace(
        '__DATA__', json.dumps(data).replace('<', r'\u003c'))


@app.get('/', response_class=HTMLResponse)
def home():
    return render()


@app.post('/compare')
def compare(case: str, request: Request):
    if request.headers.get('x-inferflow') != 'compare' or case not in CASES:
        raise HTTPException(400, 'Choose a lab example.')
    if not busy.acquire(False):
        raise HTTPException(409, 'Another comparison is running.')
    try:
        with server(cache_lab=True) as engine:
            engine.generate('Say hi.', 4)
            return pair(engine, case)
    finally:
        busy.release()


if __name__ == '__main__':
    (ROOT/'prefix-report.html').write_text(render(), encoding='utf-8')
