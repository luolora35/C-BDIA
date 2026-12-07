"""Print a batch plan by default; --execute runs it sequentially."""
import argparse,json,shlex,subprocess,sys
from pathlib import Path

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--repo',required=True,type=Path)
    p.add_argument('--model',required=True,type=Path)
    p.add_argument('--output',required=True,type=Path)
    p.add_argument('--method',choices=['ddim','bdia','cddim','cbdia'],default='cbdia')
    p.add_argument('--category',choices=['style','object','attribute','background'])
    p.add_argument('--task',help='Exact task ID or sequence name')
    p.add_argument('--steps',type=int,default=50)
    p.add_argument('--cache-threshold',type=float,default=0.14)
    p.add_argument('--gamma',type=float,default=0.5)
    p.add_argument('--seed',type=int,default=0)
    p.add_argument('--execute',action='store_true')
    a=p.parse_args();root=Path(__file__).resolve().parents[1]
    rows=json.loads((root/'manifest.json').read_text())
    rows=[r for r in rows if (not a.category or r['category']==a.category) and (not a.task or a.task in [r['task_id'],r['sequence']])]
    if not rows:p.error('No matching task')
    for r in rows:
        run=f'{a.method}_T{a.steps}_cache{a.cache_threshold:g}_gamma{a.gamma:g}_seed{a.seed}'
        cmd=[sys.executable,str(root/'scripts/run_one.py'),'--repo',str(a.repo.resolve()),'--model',str(a.model.resolve()),
            '--config',str(root/r['config']),'--output',str(a.output.resolve()/run/r['task_id']),
            '--method',a.method,'--steps',str(a.steps),'--cache-threshold',str(a.cache_threshold),'--gamma',str(a.gamma),'--seed',str(a.seed)]
        print(shlex.join(cmd),flush=True)
        if a.execute:subprocess.run(cmd,check=True)
    print(f'{len(rows)} tasks '+('executed' if a.execute else 'planned; add --execute to run'))

if __name__=='__main__':main()
