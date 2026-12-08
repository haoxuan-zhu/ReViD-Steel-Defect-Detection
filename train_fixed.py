"""Reproduce the selected six-stage training recipe without post-training search."""
from pathlib import Path
import argparse,json,os,subprocess,sys
ROOT=Path(__file__).resolve().parent
STAGES=(('base',44),('robust',7),('contrastive',1),('denoising',3),('context',1),('stabilize',1))

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--data',type=Path,required=True)
    p.add_argument('--output',type=Path,required=True)
    p.add_argument('--tmp-dir',type=Path,required=True)
    p.add_argument('--prefix-python',type=Path,default=Path(sys.executable))
    p.add_argument('--later-python',type=Path,default=Path(sys.executable))
    p.add_argument('--prepare-only',action='store_true',help='Prepare base data only; does not claim later training passed')
    a=p.parse_args()
    assert sys.platform=='linux','Use the documented Linux/CUDA environment'
    assert a.data.is_dir() and a.tmp_dir.is_dir()
    output=a.output.resolve();output.mkdir(parents=True,exist_ok=False)
    previous=None;records=[]
    for stage,epoch in STAGES:
        folder=output/stage
        python=a.later_python if stage in ('context','stabilize') else a.prefix_python
        cmd=[str(python.absolute()),str(ROOT/'train.py'),'--stage',stage,'--data',str(a.data.resolve()),
             '--output',str(folder),'--tmp-dir',str(a.tmp_dir.resolve())]
        if previous:cmd+=['--initial-weights',str(previous)]
        if a.prepare_only:cmd+=['--prepare-only']
        with (output/(stage+'.log')).open('xb') as log:
            subprocess.run(cmd,stdin=subprocess.DEVNULL,stdout=log,stderr=subprocess.STDOUT,check=True)
        if a.prepare_only:return
        chosen=json.loads((folder/'training/fixed_reproduction/selection.json').read_text(encoding='utf-8'))
        assert chosen['stage']==stage and chosen['epoch']==epoch
        previous=Path(chosen['path']);assert previous.is_file()
        records.append(chosen)
        (output/'progress.json').write_text(json.dumps(records,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
    (output/'completion.json').write_text(json.dumps(dict(status='completed_fixed_training',stages=records,
        final_weight=str(previous),inference_recipe=str(ROOT/'configs/inference.json'),
        post_training_search=False,final_prediction_not_yet_run=True),ensure_ascii=False,indent=2)+'\n',encoding='utf-8')

if __name__=='__main__':main()
