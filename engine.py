"""InferFlow • local, sequential Qwen3 inference over llama.cpp."""
from contextlib import contextmanager
import json
import os
from pathlib import Path
import secrets
import socket
import subprocess
from time import perf_counter, sleep
from urllib.error import URLError
from urllib.request import build_opener, ProxyHandler, Request

ROOT = Path(__file__).resolve().parent
CONTEXT = 2048
THREADS = 4


def runtime():
    if 'INFERFLOW_RUNTIME' in os.environ:
        return Path(os.environ['INFERFLOW_RUNTIME']).resolve()
    local = ROOT/'runtime'
    return local


def payload(question, limit):
    if not question.strip() or not 1 <= limit <= 256:
        raise ValueError('Enter a question and a limit of 1–256 tokens.')
    if '<|' in question:
        raise ValueError('Chat control tokens are reserved.')
    # Qwen3 chat format with an empty thinking block for direct answers.
    prompt = ('<|im_start|>user\n' + question.strip() +
              '<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n')
    return dict(prompt=prompt, n_predict=limit, temperature=0, seed=42,
                stream=True, cache_prompt=False, return_tokens=True)


@contextmanager
def server(slots=1, *, cache_lab=False, draft=None, log_name=None):
    path = runtime()
    exe = path/'bin'/('llama-server.exe' if os.name=='nt' else 'llama-server')
    model = path/'model.gguf'
    if not (exe.is_file() and model.is_file()):
        raise FileNotFoundError('Set INFERFLOW_RUNTIME to a folder with model.gguf and bin/llama-server.')
    with socket.socket() as reserve:
        reserve.bind(('127.0.0.1',0))
        port = reserve.getsockname()[1]
    url = f'http://127.0.0.1:{port}'
    http = build_opener(ProxyHandler({}))
    key = secrets.token_urlsafe(32)
    http.addheaders = [("Authorization", "Bearer "+key)]
    args = [str(exe), '-m', str(model), '--host','127.0.0.1','--port',str(port),
            '-t',str(THREADS),'-tb',str(THREADS),'-ngl','0','-c',str(CONTEXT*slots),'-np',str(slots)]
    if slots>1:
        args.extend(['--cont-batching','--metrics'])
    if cache_lab:
        args.extend(['-cram','0','-lv','4'])
    if draft is not None:
        if draft not in (0, 4, 8):
            raise ValueError('Unsupported draft length')
        args.extend(['--spec-type', 'ngram-simple' if draft else 'none'])
        if draft:
            args.extend(['--spec-ngram-simple-size-n', '3',
                         '--spec-ngram-simple-size-m', str(draft)])
    if log_name is None:
        log_name = 'batch.log' if slots > 1 else 'server.log'
        if cache_lab:
            log_name = 'cache.log'
        if draft is not None:
            log_name = 'spec.log'
    if Path(log_name).name != log_name or not log_name.endswith('.log'):
        raise ValueError('Expected a local log filename')
    with (ROOT/log_name).open('w') as log:
        start = perf_counter()
        proc = subprocess.Popen(args, env=dict(os.environ, LLAMA_API_KEY=key), stdout=log, stderr=log,
                                creationflags=getattr(subprocess,'CREATE_NO_WINDOW',0))
        try:
            while proc.poll() is None and perf_counter()-start < 90:
                try:
                    with http.open(url+'/health',timeout=2) as response:
                        if response.status == 200:
                            break
                except (URLError,TimeoutError):
                    sleep(.15)
            else:
                raise RuntimeError(f'Server failed to become ready. Check {log_name}.')
            yield Engine(http,url,(perf_counter()-start)*1000)
        finally:
            if proc.poll() is None:
                proc.terminate()
                try:
                    proc.wait(timeout=5)
                except subprocess.TimeoutExpired:
                    proc.kill()
                    proc.wait()


class Engine:
    def __init__(self,http,url,startup_ms):
        self.http, self.url, self.startup_ms = http,url,startup_ms

    def stream(self, data):
        req = Request(self.url+'/completion',json.dumps(data).encode(),
                      {'Content-Type':'application/json'})
        with self.http.open(req,timeout=90) as response:
            for line in response:
                if line.startswith(b'data:'):
                    raw = line[5:].strip()
                    if raw == b'[DONE]':
                        break
                    event = json.loads(raw)
                    if 'error' in event:
                        raise RuntimeError(str(event['error']))
                    yield event

    def generate(self, question, limit=96, emit=None):
        data = payload(question,limit)
        return consume(self.stream(data),emit)


def consume(events, emit=None, clock=perf_counter):
    # stream() is lazy. The timer includes the local HTTP request.
    start = clock()
    first = visible = None
    chunks = []
    for event in events:
        elapsed = (clock()-start)*1000
        text = event.get('content','')
        if first is None and (event.get('tokens') or text):
            first = elapsed
        if text:
            if visible is None and text.strip():
                visible = elapsed
            chunks.append(text)
            if emit:
                emit(text)
        if event.get('stop'):
            if event.get('truncated'):
                raise ValueError('Input exceeded context. Use a shorter question.')
            if first is None or visible is None:
                raise RuntimeError('No visible answer received.')
            timings = event['timings']
            return dict(text=''.join(chunks), input_tokens=event['tokens_evaluated'],
                        output_tokens=event['tokens_predicted'], stop=event['stop_type'],
                        ttft_ms=first, visible_ms=visible, total_ms=elapsed,
                        prompt_ms=timings['prompt_ms'], cache_tokens=timings['cache_n'],
                        decode_ms=timings['predicted_ms'])
    raise RuntimeError('Connection ended without a final event.')
