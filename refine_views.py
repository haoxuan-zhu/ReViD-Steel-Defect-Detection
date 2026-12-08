"""Compare up to two category-specific view removals using the full validation inputs."""
import argparse,copy,itertools,json,sys
from pathlib import Path
ROOT=Path(__file__).resolve().parent;sys.path.insert(0,str(ROOT/'src'))
from search import read,save,load_raw,replay,decode
from postprocess import postprocess
from evaluate_detections import GroundTruth
from semifinal_metrics import metrics
from tta_selection import _prefix_job,point,scalar
import numpy as np
CASES=['all','no_clahe','no_dark_gamma','no_bright_gamma','geometric_only','no_highres']
def main():
 p=argparse.ArgumentParser(description=__doc__);p.add_argument('--search',type=Path,required=True);p.add_argument('--output',type=Path,required=True);a=p.parse_args()
 root=a.search.resolve();D=read(root/'dataset.json');receipts=read(root/'receipts.json');cfg=read(root/'inference.json');out=a.output.resolve();out.mkdir(parents=True,exist_ok=False)
 assert len(D['sizes'])==len(receipts)==1920 and D['source_count']==640
 stats={};all_truth=[GroundTruth(**g)for g in D['ground_truths']]
 for ci in range(9):
  options=CASES if ci<8 else ['all'];buckets={case:[]for case in options}
  for r in receipts:
   v=load_raw(r)
   for case in options:
    c=copy.deepcopy(cfg);c['class_view_masks'][ci]=case
    # Other categories have no rows, preserving the executed per-class path.
    raw=[x for x in v['rows']if x['category_id']==ci+1]
    buckets[case].extend(postprocess(raw,v['image_id'],v['size'],c))
  gt=[g for g in all_truth if g.category==D['classes'][ci]]
  for case,rows in buckets.items():
   _,_,th,values=_prefix_job((0,ci,D['classes'][ci],gt,rows,D['sizes']))
   stats[ci,case]=np.zeros(3) if th is None else values[-1]
  save(out/f'class{ci}.json',{case:stats[ci,case].tolist()for case in options})
 candidates=[]
 def add(cases):
  m=scalar(point(sum((stats[ci,case]for ci,case in enumerate(cases)),np.zeros(3))[None,:],len(all_truth)),0)
  candidates.append(dict(cases=cases,metrics=m))
 add(['all']*9)
 for count in [1,2]:
  for indices in itertools.combinations(range(8),count):
   for values in itertools.product(CASES[1:],repeat=count):
    cases=['all']*9
    for ci,case in zip(indices,values):cases[ci]=case
    add(cases)
 assert len(candidates)==741
 winner=max(candidates,key=lambda x:(x['metrics']['score'],x['metrics']['ap50'],x['metrics']['recall'],x['metrics']['precision'],-sum(c!='all'for c in x['cases'])))
 cfg['class_view_masks']=winner['cases'];rows,actual=replay(receipts,cfg,D)
 for k in ['score','ap50','recall','precision','tp','fp']:assert abs(actual[k]-winner['metrics'][k])<1e-9
 save(out/'inference.json',cfg);save(out/'validation_predictions.json',rows);save(out/'metrics.json',actual)
 save(out/'selection.json',dict(candidates=candidates,selected=winner,validation_sources=640,validation_inputs=1920,thresholds_refitted=False,test_used=False,platform_used=False,interpretation='Selection on reused validation data; no independent generalization claim.'))
if __name__=='__main__':main()
