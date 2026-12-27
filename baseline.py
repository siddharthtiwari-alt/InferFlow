"""Run serial CPU inference or a controlled benchmark. No external packages."""
import argparse
import hashlib
import json
import platform
from statistics import median
from time import perf_counter
from urllib.error import HTTPError, URLError
from engine import ROOT, THREADS, CONTEXT, server, runtime

SIZES = {'Short':0, 'Medium':12, 'Long':48}
LIMIT = 32
ROUNDS = 6


def question(size):
    return ('Context:\n' + 'The local library opens at nine every morning.\n'*SIZES[size]
            + 'Write a detailed numbered list of ten ways to learn programming.')


def benchmark(engine):
    engine.generate('Count to ten.',16)  # untimed warm-up
    rows = []
    order = list(SIZES)
    start = perf_counter()
    for n in range(ROUNDS):
        # Rotate to avoid making the long request last every time.
        for size in order:
            r = engine.generate(question(size),LIMIT)
            if r['cache_tokens'] != 0:
                raise RuntimeError('Unexpected prompt reuse. Cannot label this baseline uncached.')
            rows.append(dict(size=size,round=n+1,**r))
            print(f"{n+1} {size:6} {r['input_tokens']:4} in {r['output_tokens']:3} out "
                  f"TTFT {r['ttft_ms']:7.1f} ms | total {r['total_ms']:7.1f} ms",flush=True)
        order = order[1:]+order[:1]
    return dict(startup_ms=engine.startup_ms,elapsed_s=perf_counter()-start,rows=rows,
                prompts={s:question(s) for s in SIZES},threads=THREADS,context=CONTEXT,
                python=platform.python_version(),system=platform.system(),limit=LIMIT)


def summarize(d):
    rows = d['rows']
    for size in SIZES:
        group = [r for r in rows if r['size']==size]
        print(size,'median ms (first / visible / total):',
              *(round(median(r[k] for r in group),1) for k in ['ttft_ms','visible_ms','total_ms']))
    print('Output tokens/s including input processing:',
          round(sum(r['output_tokens'] for r in rows)/d['elapsed_s'],2))


def dashboard(data):
    template = (ROOT/'templates/dashboard.html').read_text(encoding='utf-8-sig')
    raw = json.dumps(data).replace('<',r'\u003c')
    (ROOT/'baseline-report.html').write_text(template.replace('__DATA__',raw),encoding='utf8')


def save(d):
    path = ROOT/'data/baseline.json'
    tmp = path.with_suffix('.tmp')
    tmp.write_text(json.dumps(d,indent=2),encoding='utf8')
    tmp.replace(path)
    dashboard(d)


def main():
    parser = argparse.ArgumentParser()
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument('--ask')
    mode.add_argument('--benchmark',action='store_true')
    mode.add_argument('--replay',action='store_true')
    parser.add_argument('--limit',type=int,default=96)
    args = parser.parse_args()
    if args.replay:
        data = json.loads((ROOT/'data/baseline.json').read_text(encoding='utf8'))
        dashboard(data)
        summarize(data)
        return
    with server() as engine:
        print(f'CPU server ready in {engine.startup_ms:.0f} ms.')
        if args.benchmark:
            data = benchmark(engine)
            with (runtime()/'model.gguf').open('rb') as source:
                data['sha256'] = hashlib.file_digest(source,'sha256').hexdigest()
            save(data)
            summarize(data)
            return
        while True:
            q = args.ask if args.ask is not None else input('Question (blank to exit): ')
            if not q.strip():
                break
            r = engine.generate(q,args.limit,lambda s:print(s,end='',flush=True))
            print(f"\n{r['input_tokens']} in / {r['output_tokens']} out | first token "
                  f"{r['ttft_ms']:.1f} ms | total {r['total_ms']:.1f} ms | stop {r['stop']}")
            if args.ask is not None:
                break


if __name__ == '__main__':
    try:
        main()
    except HTTPError as exc:
        raise SystemExit(f'Local server rejected request ({exc.code}). Check prompt length and server.log.')
    except (RuntimeError, ValueError, OSError, URLError) as exc:
        raise SystemExit(str(exc))
    except (KeyboardInterrupt, EOFError):
        print('Stopped.')
