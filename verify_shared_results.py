"""Offline replay of compact evidence; no model/API calls."""
import json
import math
from pathlib import Path
import sys
from statistics import mean

ROOT=Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT/'code'))
from hypoguide.util import read,digest,sha
from hypoguide.tasks import Causal,State
from hypoguide.official import Official

data=ROOT/'code/data'
manifest=read(data/'manifest.json')
for part in ['public','evaluator']:
    assert sha(data/part/'dev.json')==manifest['splits']['dev'][part+'_sha256']
cases={r['id']:r for r in read(data/'public/dev.json')}
gold={r['id']:r for r in read(data/'evaluator/dev.json')}
summaries=read(ROOT/'reports/m_evaluation/results.json')['summaries']
count=0
for label,expected in summaries.items():
    folder=ROOT/'evidence'/label
    config=read(folder/'config.json')
    assert digest(config)==expected['config_sha256']
    for rel,h in config['source_hashes'].items():
        current = ROOT/'code'/rel
        historical = ROOT/'evidence/source'/rel
        source = current if current.exists() and sha(current)==h else historical
        assert source.exists() and sha(source)==h,rel
    if config['checkpoint_sha256'] and (ROOT/'code/checkpoints/gru-dev32-v2/epoch-005.pt').exists():
        assert sha(ROOT/'code/checkpoints/gru-dev32-v2/epoch-005.pt')==config['checkpoint_sha256']
    grouped={cid:[] for cid in cases}
    for line in (folder/'candidates.jsonl').read_text(encoding='utf-8').splitlines():
        row=json.loads(line);grouped[row['case_id']].append(row)
    checked=[]
    for ep in expected['episodes']:
        cid=ep['id'];state=State(Causal(cases[cid]));official=Official(state.task)
        seen,found=set(),set();nvalid=0;errors=0;curve=[]
        solutions=set(gold[cid]['solutions'])
        rows=grouped[cid]
        for i,r in enumerate(rows):
            assert r['index']==i
            assert digest(state.snapshot())==r['before_digest']
            outcome=state.observe(r['response'])
            assert digest(outcome)==digest(r['outcome'])
            parsed,valid,key=official.inspect(outcome['value'])
            assert valid==outcome['valid']
            if parsed:seen.add(key)
            if valid:
                assert outcome['value'] in solutions
                found.add(key);nvalid+=1
            errors+=bool(r['error'])
            curve.append({'attempts':i+1,'distinct_valid':len(found),'recovery':len(found)/gold[cid]['reference_count']})
        n=len(rows)
        values={'attempts':n,'distinct_valid':len(found),'errors':errors,'validity':nvalid/n,
                'uniqueness':len(seen)/n,'recovery':len(found)/gold[cid]['reference_count']}
        for k,v in values.items():assert math.isclose(v,ep[k],abs_tol=1e-12),(label,cid,k,v,ep[k])
        assert curve==ep['curve']
        assert n==ep['allowed']==gold[cid]['reference_count']
        checked.append(values);count+=n
    for k,v in expected['metrics'].items():
        assert math.isclose(mean(ep[k] for ep in checked),v,abs_tol=1e-12)
    print(label,'PASS',sum(x['attempts'] for x in checked),'candidates',flush=True)
assert count==9558 and len(summaries)==6
result={'status':'passed','runs':6,'candidates':count,'checked':['source hashes','selected checkpoint hash when locally available',
    'dev data hashes','public state replay','stored online outcomes','official validity',
    'reference membership','per-case V/U/R','all coverage curves','run macro means'],
    'not_checked':['omitted model weights in the public repository','full token probability replay','HTTP cost re-aggregation from omitted requests',
                   'unseen test generalization','independent agent audit']}
p=ROOT/'checks/offline_verification.json';p.parent.mkdir(exist_ok=True)
p.write_text(json.dumps(result,ensure_ascii=False,indent=2),encoding='utf-8')
print('PASS:',count,'exported outputs; no model calls.')
