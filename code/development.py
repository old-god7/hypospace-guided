"""Predeclared Causal-only collection, longer training, and generation comparison."""
import argparse
import csv
import sys
import time
from pathlib import Path
from statistics import mean

from hypoguide.util import ROOT, read, write, digest, source_hashes, sha
from hypoguide.experiment import run
from hypoguide.training import train

DIRECTORY=ROOT/'development'
PREFIX='dev32-v2'
CHECKPOINT='gru-dev32-v2'
EPOCHS=[1,5,10,20,30]
STRENGTHS=[0.25,1.0]
SEEDS=[430101,430107]


def plan():
    return {'purpose':'Steps 1 and 2: collect 12 train / 4 dev, compare checkpoints and guidance; no test',
            'data_sha256':digest(read(ROOT/'data/manifest.json')),'source_hashes':source_hashes(),
            'budget_per_case':32,'epochs_train':30,'epochs_evaluate':EPOCHS,'strengths':STRENGTHS,
            'seeds':SEEDS,'selection':'seed0 macro Recovery, then mean distinct valid; ties prefer weaker guidance and earlier epoch',
            'confirmation':'selected candidate vs same-client/native baseline on seed1; all dev, not unseen test',
            'controls':['same-client strength=0','team native','uniform current grammar','uniform + selected critic','untrained epoch0 + selected strength'],
            'paid_api_calls':0,'final_test_allowed':False}


def name(label):
    return PREFIX+'-'+label


def perform(label,split='dev',seed=SEEDS[0],**kwargs):
    full=name(label)
    write(DIRECTORY/'state.json',{'stage':label,'running':True,'updated_ns':time.time_ns()})
    print('START',label,flush=True)
    run(full,split,budget=32,seed=seed,**kwargs)
    summary=read(ROOT/f'runs/{full}/summary.json')
    print('DONE',label,summary['metrics'],flush=True)
    return summary


def selection_key(row):
    return (-row['metrics']['recovery'],-row['metrics']['distinct_valid'],row['strength'],row['epoch'])


def execute():
    DIRECTORY.mkdir(exist_ok=True)
    protocol=plan()
    if (DIRECTORY/'protocol.json').exists():
        if read(DIRECTORY/'protocol.json') != protocol:
            raise ValueError('Development protocol/source changed; preserve old version before another study')
    else:
        write(DIRECTORY/'protocol.json',protocol)
    perform('train',split='train')
    base=perform('base-s0')
    native=perform('native-s0',mode='native')
    checkpoint_dir=ROOT/'checkpoints'/CHECKPOINT
    if not checkpoint_dir.exists():
        write(DIRECTORY/'state.json',{'stage':'training-30-epochs','running':True})
        train(CHECKPOINT,ROOT/f'runs/{name("train")}',ROOT/f'runs/{name("base-s0")}',epochs=30,device='cuda')
    else:
        cfg=read(checkpoint_dir/'config.json')
        report=read(checkpoint_dir/'report.json')
        if cfg['source_hashes']!=source_hashes() or cfg['data_sha256']!=protocol['data_sha256']:
            raise ValueError('Saved training version differs')
        for filename,expected in report['epoch_checkpoints'].items():
            if sha(checkpoint_dir/filename)!=expected:
                raise ValueError('Saved epoch checkpoint changed')
    import torch
    torch.cuda.empty_cache()
    grid=[]
    for epoch in EPOCHS:
        for strength in STRENGTHS:
            label=f'e{epoch:02d}-l{strength:g}-s0'
            summary=perform(label,strength=strength,checkpoint=str(checkpoint_dir/f'epoch-{epoch:03d}.pt'))
            grid.append({'label':label,'epoch':epoch,'strength':strength,'metrics':summary['metrics'],
                         'cost':summary['cost'],'episodes':summary['episodes']})
            write(DIRECTORY/'grid.json',grid)
    chosen=min(grid,key=selection_key)
    write(DIRECTORY/'selected.json',{'chosen':chosen,'baseline':base['metrics'],'native':native['metrics'],
          'development_only':True,'better_than_same_client_seed0':chosen['metrics']['recovery']>base['metrics']['recovery']})
    checkpoint=str(checkpoint_dir/f'epoch-{chosen["epoch"]:03d}.pt')
    strength=chosen['strength']
    perform('base-s1',seed=SEEDS[1])
    perform('native-s1',seed=SEEDS[1],mode='native')
    perform('selected-s1',seed=SEEDS[1],checkpoint=checkpoint,strength=strength)
    for i,seed in enumerate(SEEDS):
        perform(f'uniform-s{i}',seed=seed,proposal='uniform')
        perform(f'uniform-guided-s{i}',seed=seed,proposal='uniform',checkpoint=checkpoint,strength=strength)
    perform('untrained-s0',checkpoint=str(checkpoint_dir/'epoch-000.pt'),strength=strength)
    report_results()
    write(DIRECTORY/'state.json',{'stage':'complete','running':False,'test_run':False})


def report_results():
    chosen=read(DIRECTORY/'selected.json')['chosen']
    labels=['base-s0','native-s0',chosen['label'],'base-s1','native-s1','selected-s1',
            'uniform-s0','uniform-s1','uniform-guided-s0','uniform-guided-s1','untrained-s0']
    summaries={label:read(ROOT/f'runs/{name(label)}/summary.json') for label in labels}
    def pair(a,b):
        x={r['id']:r for r in a['episodes']}
        return [{'id':r['id'],'recovery_diff':r['recovery']-x[r['id']]['recovery'],
                 'distinct_diff':r['distinct_valid']-x[r['id']]['distinct_valid']} for r in b['episodes']]
    pair0=pair(summaries['base-s0'],summaries[chosen['label']])
    pair1=pair(summaries['base-s1'],summaries['selected-s1'])
    result={'selected_epoch':chosen['epoch'],'selected_strength':chosen['strength'],
            'all_development_not_test':True,'summaries':{k:{'metrics':v['metrics'],'cost':v['cost']} for k,v in summaries.items()},
            'paired_vs_same_client':{'selection_seed':pair0,'confirmation_seed':pair1},
            'training':read(ROOT/f'checkpoints/{CHECKPOINT}/report.json'),
            'selection_bias':'10 variants selected on four dev tasks; confirmation reuses tasks with a new sampling seed; no generalization claim',
            'unseen_test_used':False}
    write(DIRECTORY/'results.json',result)
    lines=['# 第 1、2 步：Causal 数据扩充与训练／引导比较','',
           '仅训练与开发；未使用最终测试集，未运行 3D／Boolean。所有费用为本地计算，无付费 API。',
           '',f'按预先固定的开发指标选择：epoch **{chosen["epoch"]}**，引导强度 **{chosen["strength"]}**。它是开发候选，不自动等于有效改进。','',
           '| 变体 | V | U | R | 平均新合法图 | 候选数 | 模型请求秒数 |','|---|---:|---:|---:|---:|---:|---:|']
    for label,s in summaries.items():
        m,c=s['metrics'],s['cost']
        lines.append(f"| {label} | {m['validity']:.2%} | {m['uniqueness']:.2%} | {m['recovery']:.2%} | {m['distinct_valid']:.2f} | {c['candidate_slots']} | {c['completion_request_seconds']:.2f} |")
    lines+=['','## 全部 epoch／强度比较','',
            '| epoch | 强度 | R | 平均新合法图 |','|---:|---:|---:|---:|']
    for r in read(DIRECTORY/'grid.json'):
        lines.append(f"| {r['epoch']} | {r['strength']} | {r['metrics']['recovery']:.2%} | {r['metrics']['distinct_valid']:.2f} |")
    lines+=['','## 训练与局限','',
            f"实际梯度更新：{result['training']['gradient_updates']}；按预测 log-loss 选出的 epoch：{result['training']['best_epoch']}，不替代上述实际生成选择。",
            '固定每题 32 个候选是本轮开发协议，不是 benchmark 的唯一预算。语法耗尽可早停，所有失败保留。',
            '四题开发样本较小且用于多配置选择；第二种子仍是同四题，不称为独立测试或可靠跨题泛化。',
            '模型请求秒数不包含全部语法、CPU 预测与落盘成本；完整成本见各运行 summary 与原始轨迹。',
            '置信度与稳定性应按题分析，不能把同题输出或前缀当作独立实例扩大样本量。',
            '代码、原始概率与逐步选择留存在 runs/；checkpoint 按 epoch 保存，全部结果保留，不仅展示最佳项。','']
    (ROOT/'DEVELOPMENT_RESULTS.md').write_text('\n'.join(lines),encoding='utf-8')
    print('RESULTS',{'epoch':chosen['epoch'],'strength':chosen['strength'],
                     'seed0_R_diff':mean(r['recovery_diff'] for r in pair0),
                     'seed1_R_diff':mean(r['recovery_diff'] for r in pair1)},flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--report-only',action='store_true')
    args=parser.parse_args()
    if args.report_only:
        report_results()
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
