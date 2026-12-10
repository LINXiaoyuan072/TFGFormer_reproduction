"""Two-shard E1-E4 matrix requested for the Transformer course presentation."""
from __future__ import annotations
import argparse, json, subprocess
from pathlib import Path

ROOT=Path(__file__).resolve().parents[2]

def main():
    p=argparse.ArgumentParser();p.add_argument('--gpu',type=int,required=True);p.add_argument('--shard',type=int,required=True);p.add_argument('--shards',type=int,default=2)
    p.add_argument('--data',type=Path,default=ROOT/'data/processed/hardanger_paper_random');p.add_argument('--python',type=Path,default=ROOT/'.venv310/bin/python');a=p.parse_args()
    jobs=[]
    for model in ['TFGFormer','DilateFormer']:
        for scenario in ['S25','S50','S75']:
            for seed in range(3): jobs.append((model,scenario,seed,'full'))
    for variant in ['standard_mha','without_msdf']:
        for seed in range(3): jobs.append(('TFGFormer','S75',seed,variant))
    jobs=[job for index,job in enumerate(jobs) if index%a.shards==a.shard]
    failures=[]
    for index,(model,scenario,seed,variant) in enumerate(jobs,1):
        label=model if variant=='full' else variant
        out=ROOT/'results/course_reproduction/hardanger_full'/label/scenario/f'seed_{seed}'
        if (out/'run.json').exists() and json.loads((out/'run.json').read_text()).get('status')=='completed': continue
        if out.exists(): out=out.with_name(out.name+'_retry')
        cmd=[str(a.python),str(ROOT/'scripts/full_reproduction/train_hardanger_full.py'),'--data',str(a.data),'--protocol',str(ROOT/'configs/protocols/released_code_exact.json'),'--scenario',scenario,'--seed',str(seed),'--output',str(out),'--device',f'cuda:{a.gpu}','--model',model,'--variant',variant]
        print(f'COURSE_JOB {index}/{len(jobs)} {label} {scenario} seed={seed}',flush=True)
        code=subprocess.run(cmd).returncode
        if code: failures.append({'model':label,'scenario':scenario,'seed':seed,'returncode':code})
    print(json.dumps({'shard':a.shard,'failures':failures},indent=2))
    if failures: raise SystemExit(1)

if __name__=='__main__':main()
