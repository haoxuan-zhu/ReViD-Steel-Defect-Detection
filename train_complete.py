"""Retrain all stages and select each handoff on the full labelled validation set."""
import argparse,json,subprocess,sys
from pathlib import Path
ROOT=Path(__file__).resolve().parent
from train_fixed import STAGES

def read(p):return json.loads(p.read_text(encoding='utf8'))
def save(p,v):p.write_text(json.dumps(v,ensure_ascii=False,indent=2),encoding='utf8')
def run(command,log):
 with log.open('xb') as f:subprocess.run(command,stdin=subprocess.DEVNULL,stdout=f,stderr=subprocess.STDOUT,check=True)
def main():
 p=argparse.ArgumentParser(description=__doc__);p.add_argument('--data',type=Path,required=True);p.add_argument('--output',type=Path,required=True);p.add_argument('--tmp-dir',type=Path,required=True);p.add_argument('--prefix-python',type=Path,default=Path(sys.executable));p.add_argument('--later-python',type=Path,default=Path(sys.executable));p.add_argument('--eval-devices',default='auto');p.add_argument('--workers',type=int,default=32);a=p.parse_args()
 assert sys.platform=='linux';out=a.output.resolve();out.mkdir(parents=True,exist_ok=False);previous=None;best_score=None;best_config=None;records=[]
 for stage,_ in STAGES:
  python=str((a.later_python if stage in ('context','stabilize') else a.prefix_python).absolute())
  folder=out/stage;cmd=[python,str(ROOT/'train.py'),'--mode','complete','--stage',stage,'--data',str(a.data.resolve()),'--output',str(folder),'--tmp-dir',str(a.tmp_dir.resolve())]
  if previous:cmd+=['--initial-weights',str(previous)]
  run(cmd,out/(stage+'.log'))
  weights=[]
  for n in ['best_ema.pth','best_ap.pth']:
   weight=folder/'training'/n
   if weight.exists():
    import hashlib
    with weight.open('rb')as f:digest=hashlib.file_digest(f,'sha256').hexdigest()
    if digest not in [d for _,d in weights]:weights.append((weight,digest))
  assert weights,'No complete candidate weights'
  candidates=[]
  for i,(weight,digest)in enumerate(weights):
   val=folder/f'full_validation_{i}';search=folder/f'search_{i}'
   run([str(a.later_python.absolute()),str(ROOT/'validate.py'),'--data',str(a.data.resolve()),'--output',str(val),'--devices',a.eval_devices,'--weights',str(weight),'--save-raw'],out/f'{stage}.validation{i}.log')
   run([str(a.later_python.absolute()),str(ROOT/'search.py'),'--data',str(a.data.resolve()),'--validation-run',str(val/'predict'),'--output',str(search),'--workers',str(a.workers)],out/f'{stage}.search{i}.log')
   result=read(search/'metrics.json');candidates.append(dict(weight=str(weight),sha256=digest,config=str(search/'inference.json'),metrics=result,search=str(search)))
  winner=max(candidates,key=lambda c:tuple(c['metrics'][k]for k in ['score','ap50','recall','precision']))
  retained=best_score is not None and winner['metrics']['score']<=best_score
  if not retained:previous=Path(winner['weight']);best_score=winner['metrics']['score'];best_config=winner['config'];best_search=winner['search']
  records.append(dict(stage=stage,candidates=candidates,retained_previous=retained,selected_weight=str(previous),selected_config=best_config,score=best_score));save(out/'progress.json',records)
 refined=out/'view_selection'
 run([str(a.later_python.absolute()),str(ROOT/'refine_views.py'),'--search',best_search,'--output',str(refined)],out/'view_selection.log')
 best_config=str(refined/'inference.json')
 save(out/'completion.json',dict(status='completed_full_training_and_search',stages=records,final_weight=str(previous),inference_config=best_config,test_inference_run=False))
if __name__=='__main__':main()
