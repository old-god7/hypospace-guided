"""Frozen learned method at Q=M; same four development cases, no retraining."""
import argparse
import csv
from pathlib import Path
import sys
import time
from statistics import mean, stdev

from hypoguide.util import ROOT, read, write, sha, digest, source_hashes
from hypoguide.experiment import run

DIRECTORY = ROOT / 'm_evaluation'
PREFIX = 'm-dev-v2'
CHECKPOINT = ROOT / 'checkpoints/gru-dev32-v2/epoch-005.pt'
SEEDS = [430101,430107]


def protocol():
    data = read(ROOT/'data/manifest.json')
    return {'purpose':'User-authorized Q=M evaluation of the previously selected learned method',
            'scope':'Same four development cases already used in method selection; NOT unseen test',
            'data_sha256':digest(data),'source_hashes':source_hashes(),
            'checkpoint_sha256':sha(CHECKPOINT),'epoch':5,'strength':1.0,
            'query_multiplier':1.0,'fixed_budget':None,'seeds':SEEDS,
            'methods':['learned','team_native','same_client'],
            'allowed_candidates_per_method_seed':sum(data['splits']['dev']['reference_counts']),
            'reference_counts_scheduler_only':data['splits']['dev']['reference_counts'],
            'reference_answers_not_method_input':True,'retrain_or_retune':False,
            'budget_source':'Paper public v3 majority setting and official README examples use Q=M; official Causal CLI default is 2M',
            'protocol_difference':'Compact encoding, no retries, optional grammar exhaustion early stop; not full default runner replication',
            'resume':'Only reuse records within this exact Q=M run. Do not splice old Q=32 outputs.',
            'paid_api_calls':0,'test_split_allowed':False}


def report():
    summaries={}
    episodes=[]
    for method in ['learned','team_native','same_client']:
        for i,seed in enumerate(SEEDS):
            folder=ROOT/f'runs/{PREFIX}-{method}-s{i}'
            if not (folder/'summary.json').exists():
                continue
            s=read(folder/'summary.json')
            summaries[f'{method}-s{i}']=s
            for ep in s['episodes']:
                episodes.append({'method':method,'seed':seed,**{k:ep[k] for k in
                                  ['id','attempts','allowed','reference_count','validity','uniqueness','recovery','distinct_valid','errors']}})
    aggregate={}
    for method in ['learned','team_native','same_client']:
        values=[s for label,s in summaries.items() if label.startswith(method+'-')]
        if values:
            aggregate[method]={metric:{'mean':mean(s['metrics'][metric] for s in values),
                 'sample_std_across_seeds':stdev(s['metrics'][metric] for s in values) if len(values)>1 else None}
                 for metric in ['validity','uniqueness','recovery','distinct_valid']}
    write(DIRECTORY/'results.json',{'summaries':summaries,'aggregate':aggregate,
          'completed_runs':len(summaries),'planned_runs':6,'all_development_not_unseen_test':True})
    if episodes:
        with (DIRECTORY/'episodes.csv').open('w',encoding='utf-8',newline='') as out:
            writer=csv.DictWriter(out,fieldnames=list(episodes[0]));writer.writeheader();writer.writerows(episodes)
    lines=['# Q=M：冻结学习式前缀引导评测','',
           '仅四道已用开发题，固定第 5 轮权重和强度 1.0，不训练、不调参；最终测试集未使用。',
           '每题允许 M 个完整候选。M 来自评测调度，不进入 LLM／critic 输入。所有失败保留，无自动重试。','',
           '| 方法／种子 | V | U | R | 平均新合法图 | 实际候选 | 模型请求秒数 |',
           '|---|---:|---:|---:|---:|---:|---:|']
    for label,s in summaries.items():
        m,c=s['metrics'],s['cost']
        lines.append(f"| {label} | {m['validity']:.2%} | {m['uniqueness']:.2%} | {m['recovery']:.2%} | {m['distinct_valid']:.2f} | {c['candidate_slots']} | {c['completion_request_seconds']:.2f} |")
    lines+=['','完成运行数：'+str(len(summaries))+'/6。未完成项不计成零分。',
            '固定题目和候选预算仍不意味着相同时间／HTTP 成本。逐 token 接口和原生整段端点分开列出。',
            '这不是独立未见测试，不从结果反向选择新的 checkpoint 或参数。',
            '不能只凭最终 R 判断学习价值；覆盖曲线、无效输出与资源一并报告。','']
    (ROOT/'M_BUDGET_RESULTS.md').write_text('\n'.join(lines),encoding='utf-8')


def execute():
    DIRECTORY.mkdir(exist_ok=True)
    p=protocol()
    if (DIRECTORY/'protocol.json').exists():
        if read(DIRECTORY/'protocol.json')!=p:
            raise ValueError('Q=M protocol/source changed; retain this run and create a new version')
    else:
        write(DIRECTORY/'protocol.json',p)
    for i,seed in enumerate(SEEDS):
        for method in ['learned','team_native','same_client']:
            label=f'{method}-s{i}'
            write(DIRECTORY/'state.json',{'stage':label,'running':True,'updated_ns':time.time_ns()})
            print('START',label,'Q=M',flush=True)
            kwargs={'strength':1.0,'checkpoint':str(CHECKPOINT)} if method=='learned' else {'mode':'native'} if method=='team_native' else {}
            folder=ROOT/f'runs/{PREFIX}-{label}'
            # Completed runs are not re-executed: preserve original generation timing.
            if not (folder/'summary.json').exists():
                run(f'{PREFIX}-{label}','dev',query_multiplier=1.0,seed=seed,**kwargs)
            else:
                cfg=read(folder/'config.json')
                if cfg['source_hashes']!=p['source_hashes'] or cfg['query_multiplier']!=1.0:
                    raise ValueError('Saved Q=M run version differs')
            report()
            print('DONE',label,read(folder/'summary.json')['metrics'],flush=True)
    write(DIRECTORY/'state.json',{'stage':'complete','running':False,'test_run':False})


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--report-only',action='store_true')
    args=parser.parse_args()
    if args.report_only:
        report()
    else:
        DIRECTORY.mkdir(exist_ok=True)
        class Tee:
            def __init__(self,terminal,log):self.terminal,self.log=terminal,log
            def write(self,value):self.terminal.write(value);self.log.write(value);self.log.flush()
            def flush(self):self.terminal.flush();self.log.flush()
        with (DIRECTORY/'progress.log').open('a',encoding='utf-8') as log:
            sys.stdout=Tee(sys.stdout,log)
            try:execute()
            finally:sys.stdout=sys.stdout.terminal
