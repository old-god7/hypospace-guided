"""Read-only reconstruction of saved real choices, contexts, feedback and costs.

This is an executor check, not an independent-agent experiment integrity audit.
"""
import argparse
from pathlib import Path
import random
import math
import sys
import subprocess

from hypoguide.util import ROOT, read, write, digest, sha
from hypoguide.tasks import Causal, State
from hypoguide.model import context_text, load_predictor
from hypoguide.decode import conditioned_options, distribution, draw
from hypoguide.vocab import causal_pieces


def close(a,b,tolerance=1e-5):
    return len(a)==len(b) and all(math.isclose(x,y,abs_tol=tolerance,rel_tol=tolerance) for x,y in zip(a,b))


def verify(folder):
    folder=Path(folder)
    config=read(folder/'config.json')
    predictor=None
    if config['strength']:
        checkpoint=next((p for p in (ROOT/'checkpoints').glob('*/*.pt') if sha(p)==config['checkpoint_sha256']),None)
        if checkpoint is None:
            raise ValueError('Matching frozen checkpoint unavailable')
        import torch
        torch.set_num_threads(2)
        predictor=load_predictor(checkpoint)[0]
    # Check execution files against the run's own captured source; adding this
    # verifier later does not rewrite or re-version old raw outputs.
    changed=[]
    for relative,expected in config['source_hashes'].items():
        if sha(folder/'source'/relative)!=expected:
            raise ValueError('Captured source hash mismatch: '+relative)
        if sha(ROOT/relative)!=expected:
            changed.append(relative)
    # The replay must execute identical online/predictor implementations. Later
    # preparation/CLI changes can coexist with an archived pilot data version.
    for module in ('util','tasks','client','decode','model','vocab'):
        loaded=Path(sys.modules['hypoguide.'+module].__file__)
        expected=config['source_hashes']['hypoguide/'+module+'.py']
        if sha(loaded)!=expected:
            raise ValueError('Replay module differs; use --captured for old run snapshots: '+module)
    requests={p.stem:read(p) for p in (folder/'requests').glob('*.json')}
    for key,r in requests.items():
        if r['identity']!=digest({'url':config['endpoint'],'path':r['path'],'body':r['body']}):
            raise ValueError('Request hash differs: '+key)
        if r['status']!='ok':
            raise ValueError('Verifier requires complete no-error witness; failed journal retained separately')
    referenced={'model-props'} if config['proposal']=='llm' else set()
    slots=steps_checked=0
    for case_folder in sorted((folder/'episodes').iterdir()):
        state=None
        records=sorted(case_folder.glob('[0-9]*.json'))
        for path in records:
            row=read(path)
            if row['error']:
                raise ValueError('Candidate error retained; not a passing witness')
            if state is None:
                state=State(Causal(row['case']))
            if digest(state.snapshot())!=digest(row['before']):
                raise ValueError('State history mismatch')
            if context_text(state.snapshot())!=row['generation']['context']:
                raise ValueError('Context uses future/incorrect state')
            case_seed=(config['seed']+int(digest(row['case'])[:8],16))%(2**31)
            seed=case_seed+row['index']
            key=f"{row['case']['id']}-{row['index']:05d}"
            if config['mode']=='native':
                request=requests[key+'-native']
                referenced.add(key+'-native')
                body=request['body']
                if body['messages']!=[{'role':'user','content':state.prompt()}] or body['grammar']!=state.grammar() or body['seed']!=seed:
                    raise ValueError('Native team baseline prompt/grammar/seed differs')
                if request['response']['choices'][0]['message']['content']!=row['generation']['response']:
                    raise ValueError('Native output differs from raw response')
            else:
                prompt=None
                if config['proposal']=='llm':
                    r=requests[key+'-template']
                    referenced.add(key+'-template')
                    if r['body']['messages']!=[{'role':'user','content':state.prompt()}]:
                        raise ValueError('Template prompt differs')
                    prompt=r['response']['prompt']
                prefix=''
                rng=random.Random(seed)
                for index,s in enumerate(row['generation']['steps']):
                    if s['prefix']!=prefix:
                        raise ValueError('Selected prefix chain differs')
                    if config['proposal']=='llm':
                        rid=f'{key}-token-{index:03d}'
                        r=requests[rid]
                        referenced.add(rid)
                        body=r['body']
                        allowed=[c for c in causal_pieces() if state.accepts_prefix(prefix+c['text'])]
                        if body['prompt']!=prompt+prefix or body['grammar']!=state.grammar(prefix) or body['seed']!=seed+index:
                            raise ValueError('Raw probability request differs')
                        if body.get('logit_bias')!=[[c['id'],100.0] for c in allowed]:
                            raise ValueError('Equal allowed-token bias differs')
                        choices,_=conditioned_options(r['response'],allowed)
                    else:
                        allowed=[{'id':-i-1,'text':c} for i,c in enumerate(['"','0','1']) if state.accepts_prefix(prefix+c)]
                        counts=[state.completion_count(prefix+c['text']) for c in allowed]
                        choices=[{**c,'prob':n/sum(counts)} for c,n in zip(allowed,counts)]
                    if digest(choices)!=digest(s['choices']):
                        raise ValueError('Base distribution differs')
                    values=predictor.predict(row['generation']['context'],[prefix+c['text'] for c in choices]) if predictor else None
                    if predictor and not close(values,s['values']):
                        raise ValueError('Learned predictions differ')
                    q=distribution(choices,values,config['strength'],config['epsilon'],config['top_p'] if config['proposal']=='llm' else 1.0)
                    if not close(q,s['q']):
                        raise ValueError('Guidance distribution differs')
                    selected=draw(q,rng)
                    if selected!=s['selected'] or choices[selected]['text']!=s['text']:
                        raise ValueError('Sampling RNG differs')
                    prefix+=s['text']
                    steps_checked+=1
                if prefix!=row['generation']['response']:
                    raise ValueError('Final output differs from chosen tokens')
            if digest(state.observe(row['generation']['response']))!=digest(row['outcome']):
                raise ValueError('Feedback/label differs')
            slots+=1
        if len(records)!=read(case_folder/'end.json')['attempted']:
            raise ValueError('Candidate denominator differs')
    if set(requests)!=referenced:
        raise ValueError('Unaccounted requests: '+str(set(requests)^referenced))
    props=read(folder/'server_props.json') if config['proposal']=='llm' else None
    if props and (props['build_info']!='b12674-fd24ee26a' or sha(props['model_path'])!='6a1a2eb6d15622bf3c96857206351ba97e1af16c30d7a74ee38970e434e9407e'):
        raise ValueError('Inference build/model differ')
    summary=read(folder/'summary.json')
    if summary['cost']['candidate_slots']!=slots or summary['cost']['http_requests']!=len(requests):
        raise ValueError('Reported request/candidate denominator differs')
    return {'run':folder.name,'verified':True,'candidate_slots':slots,'steps_replayed':steps_checked,
            'requests_accounted':len(requests),'source_snapshot_verified':True,
            'current_source_changes':changed,'replay_core_matches_captured':True,
            'run_config_sha256':digest(config),'summary_sha256':sha(folder/'summary.json')}


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('runs',nargs='+')
    parser.add_argument('--captured',action='store_true',help='Replay with each run\'s captured Python package')
    args=parser.parse_args()
    if args.captured:
        reports=[]
        code=("import sys,runpy; from pathlib import Path; "
              "sys.path.insert(0,sys.argv[1]); import hypoguide.util as u; u.ROOT=Path(sys.argv[2]); "
              "script,folder=sys.argv[3:5]; sys.argv=[script,folder]; runpy.run_path(script,run_name='__main__')")
        for folder in args.runs:
            subprocess.run([sys.executable,'-B','-c',code,str((Path(folder)/'source').resolve()),
                            str(ROOT),str(Path(__file__).resolve()),str(Path(folder).resolve())],check=True)
            reports.extend(read(ROOT/'checks/verification.json')['runs'])
    else:
        reports=[verify(p) for p in args.runs]
    write(ROOT/'checks/verification.json',{'kind':'executor read-only replay; not independent audit','runs':reports})
    for row in reports:
        print(row)


if __name__=='__main__':
    main()
