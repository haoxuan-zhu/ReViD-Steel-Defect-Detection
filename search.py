"""Complete nine-class WBF/support/view/Soft-NMS search from fresh validation raw outputs."""
import argparse,concurrent.futures as cf,gzip,hashlib,itertools,json,multiprocessing as mp,os,sys
from pathlib import Path
ROOT=Path(__file__).resolve().parent
for name in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS'):os.environ[name]='1'
sys.path.insert(0,str(ROOT/'src'))
from common import read,save,sha
from evaluate_detections import GroundTruth
from semifinal_metrics import metrics
from nine_search import fuse_options,select,rows_key
from tta_selection import _prefix_job,point,scalar,verify_metric
from soft_nms import gaussian
from postprocess import postprocess
import numpy as np

def decode(recipe,selected):
 import copy
 out=copy.deepcopy(recipe);indices=selected['indices']
 out['class_view_policies']=[x//60 for x in indices]
 out['class_soft_nms']=[x%60>=30 for x in indices]
 out['class_support_overlaps']=[[.7,.5][(x%30)//15] for x in indices]
 out['selected']=dict(indices=[x%15 for x in indices],thresholds=selected['thresholds'])
 out['global_search_indices']=indices;out['class_view_masks']=['all']*9
 return out

def load_raw(row):
 p=Path(row['path']);assert sha(p)==row['sha256']
 with gzip.open(p,'rt',encoding='utf8') as f:return json.load(f)

def family(job):
 binding,ci,policy,soft=job;b=read(binding);D=read(b['dataset']);receipts=read(b['receipts']);root=Path(b['output']);category=D['classes'][ci]
 options=[dict(id=i,policy=policy,overlap=overlap,floor=floor,iou=iou) for i,(overlap,floor,iou) in enumerate(itertools.product([.7,.5],[.25,.5,1.],[.6,.45,.75,.3,.9]))]
 buckets={i:[] for i in range(30)}
 for r in receipts:
  v=load_raw(r);values=fuse_options(v['rows'],v['image_id'],v['size'],ci+1,options)
  for op,rows in values.items():buckets[op].extend(gaussian(rows) if soft else rows)
 gts=[GroundTruth(**g)for g in D['ground_truths']if g['category']==category];records=[];duplicates={}
 for op in range(30):
  setting=options[op];ident=(setting['iou'],setting['floor'],None if setting['floor']==1 else setting['overlap'])
  index=policy*60+int(soft)*30+op;rows=sorted(buckets.pop(op),key=rows_key)
  if ident in duplicates:
   records.append(dict(duplicates[ident],option=index));continue
  _,_,th,values=_prefix_job((index,ci,category,gts,rows,D['sizes']))
  if th is None:th,values=np.array([1.00000001,0.]),np.zeros((2,3))
  dest=root/'curves'/f'class{ci}.option{index}.npz'
  np.savez_compressed(dest,thresholds=th,values=values)
  record=dict(ci=ci,option=index,path=str(dest),sha256=sha(dest));records.append(record);duplicates[ident]=record
 save(root/'families'/f'class{ci}.policy{policy}.soft{int(soft)}.json',records)
 return records

def replay(receipts,config,D):
 rows=[]
 for r in receipts:
  v=load_raw(r);rows.extend(postprocess(v['rows'],v['image_id'],v['size'],config))
 rows.sort(key=rows_key)
 return rows,metrics([GroundTruth(**g)for g in D['ground_truths']],rows,D['sizes'],0.)

def main():
 p=argparse.ArgumentParser(description=__doc__);p.add_argument('--validation-run',required=True,type=Path);p.add_argument('--data',required=True,type=Path);p.add_argument('--output',required=True,type=Path);p.add_argument('--workers',type=int,default=min(32,len(os.sched_getaffinity(0)) if hasattr(os,'sched_getaffinity') else os.cpu_count() or 1));p.add_argument('--seed-config',type=Path);a=p.parse_args()
 if a.workers<1:p.error('--workers must be positive')
 from validate import prepare
 gts,sizes=prepare(a.data);run=a.validation_run.resolve();report=read(run/'run.json');assert report['fresh_inference'] and report['raw_saved']
 assert len(report['processed'])==len(sizes)==1920 and {Path(x).stem for x in report['processed']}==set(sizes)
 inputs={Path(x['name']).stem:x for x in report['inputs']};receipts=[];paths=sorted(run.glob('shard.*/raw/*.json.gz'))
 assert len(paths)==1920
 for path in paths:
  r=dict(path=str(path),sha256=sha(path));v=load_raw(r);name=v['image_id']
  assert v['checkpoint_sha256']==report['checkpoint_sha256'] and v['input_sha256']==inputs[name]['sha256'] and tuple(v['size'])==tuple(sizes[name])
  receipts.append(dict(r,image_id=name))
 assert len({r['image_id']for r in receipts})==1920
 out=a.output.resolve();out.mkdir(parents=True,exist_ok=False);(out/'curves').mkdir();(out/'families').mkdir()
 recipe=read(a.seed_config or ROOT/'configs/inference.json');recipe['checkpoint_sha256']=report['checkpoint_sha256']
 D=dict(classes=recipe['classes'],sizes=sizes,ground_truths=[g.__dict__ for g in gts],source_count=640)
 save(out/'dataset.json',D);save(out/'receipts.json',receipts);save(out/'binding.json',dict(dataset=str(out/'dataset.json'),receipts=str(out/'receipts.json'),output=str(out)))
 records=[]
 with cf.ProcessPoolExecutor(max_workers=min(a.workers,54),mp_context=mp.get_context('spawn')) as pool:
  futures=[pool.submit(family,(str(out/'binding.json'),ci,policy,soft))for ci in range(9)for policy in range(3)for soft in (False,True)]
  for i,f in enumerate(cf.as_completed(futures),1):records.extend(f.result());save(out/'progress.json',dict(families_complete=i,total_families=54))
 curves={}
 for r in records:
  assert sha(Path(r['path']))==r['sha256']
  with np.load(r['path'],allow_pickle=False)as z:curves[r['option'],r['ci']]=(z['thresholds'].copy(),z['values'].copy())
 assert len(curves)==1620;save(out/'curve_receipts.json',records)
 # Preserve the sequential scope: 810 plain curves, 540 fixed-policy curves, then all 1620.
 plain={(policy*30+op,ci):curves[policy*60+op,ci]for policy in range(3)for op in range(30)for ci in range(9)}
 initial=dict(indices=[0]*9,thresholds=[.001]*9)
 s1=select(plain,initial,len(gts),9,90,8);x=s1['selected'];policies=[i//30 for i in x['indices']]
 current={(op,ci):curves[policies[ci]*60+op,ci]for op in range(60)for ci in range(9)}
 s2=select(current,dict(indices=[i%30 for i in x['indices']],thresholds=x['thresholds']),len(gts),9,60,8);x=s2['selected']
 s3=select(curves,dict(indices=[policy*60+i for policy,i in zip(policies,x['indices'])],thresholds=x['thresholds']),len(gts),9,180,8)
 for n,v in [('plain',s1),('soft_nms',s2),('joint',s3)]:save(out/(n+'_selection.json'),v)
 chosen=s3['selected'];cfg=decode(recipe,chosen);rows,m=replay(receipts,cfg,D);verify_metric(chosen['point'],m)
 save(out/'inference.json',cfg);save(out/'validation_predictions.json',rows);save(out/'metrics.json',m)
 save(out/'completion.json',dict(status='completed_full_search',classes=9,source_images=640,validation_inputs=1920,curves=1620,metrics=m,checkpoint_sha256=report['checkpoint_sha256'],test_used=False,platform_used=False,global_optimality_claim=False))
 print(json.dumps(m))
if __name__=='__main__':main()
