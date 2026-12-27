import json
from spec_benchmark import ROOT, CASES, summarize
from speculative import replay, sample_demo


def build():
    rows = json.loads((ROOT/'data/spec_benchmark-results.json').read_text(encoding='utf-8'))
    stats = summarize(rows)
    traces = {}
    for name in CASES:
        sample = next(r for r in rows if r['case']==name and r['draft']==0)
        traces[name] = {k:replay([], sample['ids'], k=k) for k in (4,8)}
    raw = json.dumps(dict(rows=rows, stats=stats, cases=CASES, traces=traces,
                          demo=sample_demo())).replace('<', r'\u003c')
    html = (ROOT/'templates/speculation.html').read_text(encoding='utf-8-sig').replace('__DATA__', raw)
    (ROOT/'speculation-report.html').write_text(html, encoding='utf-8')
    for r in stats:
        print(r)


if __name__ == '__main__':
    build()
