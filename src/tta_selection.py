"""Shared exact-event validation search primitives."""
import numpy as np
from semifinal_score import scan,ROUND2_CLASSES
from semifinal_metrics import source_prediction


def prediction_objects(rows,sizes):
    return [source_prediction(r,set(sizes)) for r in rows if r["category_id"]<=9 and r["bbox"][2]>0 and r["bbox"][3]>0]


def point(values,gt):
    a=np.asarray(values);tp,fp,ap=a[...,0],a[...,1],a[...,2]/9
    p=np.divide(tp,tp+fp,out=np.zeros_like(tp),where=tp+fp>0);r=tp/gt
    return dict(tp=tp,fp=fp,ap50=ap,precision=p,recall=r,score=100*(.2*p+.6*r+.2*ap))


def best_index(m):
    mask=np.ones(np.shape(m['score']),dtype=bool)
    for field in ('score','ap50','recall','precision'):
        mask &= m[field]==m[field][mask].max()
    # Descending threshold arrays: earliest index keeps the higher threshold.
    return int(np.flatnonzero(mask)[0])


def scalar(m,i):return {k:float(v[i]) for k,v in m.items()}


def _prefix_job(job):
    option,ci,cat,gg,rr,sizes=job
    predictions=prediction_objects(rr,sizes)
    if not predictions:return option,ci,None,None
    _,curve,_=scan(gg,predictions,sizes,classes=(cat,))
    return option,ci,np.array([v['threshold'] for v in curve]),np.array([[v['tp'],v['fp'],v['ap50']] for v in curve])


def verify_metric(point,metric):
    for k in ('tp','fp','score','ap50','precision','recall'):assert abs(point[k]-metric[k])<1e-9,(k,point[k],metric[k])
