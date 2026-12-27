"""Counterfactual replay of the four-client routing split with matched processes."""
import json
from routing import ROOT, engines, run, POLICIES


def controls():
    runs = json.loads((ROOT/'data/routing-results.json').read_text())
    ref = next(r for r in runs if r['clients']==4 and r['policy']=='Adaptive')
    placement = [r['draft'] for r in ref['rows']]
    results = []
    for policy,draft in zip(POLICIES[:2], (0,4)):
        with engines((draft,draft)) as backends:
            result = run(backends,policy,4,placement=placement)
        result['matches'] = sum('error' not in a and 'error' not in b and 'error' not in b and
                                all(a[k]==b[k] for k in ('ids','text','stop'))
                                for a,b in zip(result['rows'],ref['rows']))
        results.append(result)
        print(policy,result['stats'],result['matches'],flush=True)
    (ROOT/'data/controls.json').write_text(json.dumps(results),encoding='utf-8')


if __name__=='__main__':
    controls()
