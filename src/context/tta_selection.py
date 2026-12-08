"""Bounded class-IoU/confidence searches with exact class prefix statistics."""
import numpy as np
from round2_score import scan,ROUND2_CLASSES
from native_metrics import source_prediction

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

def ranking(candidate,original,base_threshold):
    m=candidate['point'];thresholds=candidate['thresholds'];indices=candidate['indices']
    return (m['score'],m['ap50'],m['recall'],m['precision'],
        -sum(a!=b for a,b in zip(indices,original)),
        -sum(v!=base_threshold for v in thresholds),sum(thresholds),
        tuple(-i for i in indices),tuple(thresholds))


def _prefix_job(job):
    option,ci,cat,gg,rr,sizes=job
    predictions=prediction_objects(rr,sizes)
    if not predictions:return option,ci,None,None
    _,curve,_=scan(gg,predictions,sizes,classes=(cat,))
    return option,ci,np.array([v['threshold'] for v in curve]),np.array([[v['tp'],v['fp'],v['ap50']] for v in curve])

def tables(ds,uniforms,base_threshold,progress):
    import os
    from rf_cpu_budget import Budget
    from concurrent.futures import ProcessPoolExecutor
    thresholds=np.array(sorted({0.,1.00000001,base_threshold}|{r['score'] for rows in uniforms for r in rows},reverse=True))
    stats=np.zeros((5,9,len(thresholds),3),dtype=np.float64)
    jobs=[]
    for ci,cat in enumerate(ROUND2_CLASSES):
        gg=[g for g in ds['gts'] if g.category==cat];assert gg
        for option,rows in enumerate(uniforms):
            jobs.append((option,ci,cat,gg,[r for r in rows if r['category_id']==ci+1],ds['sizes']))
    with ProcessPoolExecutor(max_workers=min(48,max(1,int(Budget().cores)-8))) as pool:
        for done,(option,ci,scores,values) in enumerate(pool.map(_prefix_job,jobs),1):
            if scores is not None:
                idx=np.searchsorted(-scores,-thresholds,side='right')-1;ok=idx>=0
                stats[option,ci,ok]=values[idx[ok]]
            progress('prefix_tables',completed=done,total=len(jobs))
    return thresholds,stats


def search(ds,uniforms,original,base_threshold,max_sweeps,progress):
    thresholds,stats=tables(ds,uniforms,base_threshold,progress);gt=len(ds['gts'])
    tested={};trace=[];key=lambda r:ranking(r,original,base_threshold)
    def evaluate(indices):
        ident=tuple(indices)
        if ident not in tested:
            m=point(stats[list(indices),np.arange(9)].sum(axis=0),gt);i=best_index(m)
            tested[ident]=dict(indices=list(indices),thresholds=[float(thresholds[i])]*9,point=scalar(m,i))
        return tested[ident]
    fixed_idx=int(np.flatnonzero(thresholds==base_threshold)[0])
    fixed_m=point(stats[original,np.arange(9)].sum(axis=0),gt)
    fixed=dict(indices=list(original),thresholds=[base_threshold]*9,point=scalar(fixed_m,fixed_idx))
    refit=evaluate(original);winners=[fixed,refit]
    for start in (list(original),[0]*9):
        current=evaluate(start)
        for sweep in range(max_sweeps):
            before=current['indices'].copy()
            for ci in range(9):
                candidates=[current]
                for option in range(5):
                    proposed=current['indices'].copy();proposed[ci]=option;candidates.append(evaluate(proposed))
                current=max(candidates,key=key)
            trace.append(dict(stage='global',start=start,sweep=sweep+1,selected=current))
            progress('global_search',sweep=sweep+1,configurations=len(tested),score=current['point']['score'])
            if current['indices']==before:break
        winners.append(current)
    global_best=max(winners,key=key);global_threshold=global_best['thresholds'][0]
    # Compress each class/IoU table to its own score events, retaining controls.
    choices={}
    for option,rows in enumerate(uniforms):
        for ci in range(9):
            tt=np.array(sorted({0.,1.00000001,base_threshold,global_threshold}|{r['score'] for r in rows if r['category_id']==ci+1},reverse=True))
            indices=np.searchsorted(-thresholds,-tt);assert np.array_equal(thresholds[indices],tt)
            choices[option,ci]=(tt,stats[option,ci,indices])
    del stats
    class_winners=[global_best,refit,fixed]
    for order in (list(range(9)),list(reversed(range(9)))):
        current=global_best
        for sweep in range(max_sweeps):
            before=(current['indices'].copy(),current['thresholds'].copy())
            for ci in order:
                total=np.zeros(3)
                for cj in range(9):
                    if cj==ci:continue
                    th,values=choices[current['indices'][cj],cj]
                    ix=int(np.flatnonzero(th==current['thresholds'][cj])[0]);total+=values[ix]
                candidates=[current]
                for option in range(5):
                    th,values=choices[option,ci];m=point(total+values,gt);ix=best_index(m)
                    options=current['indices'].copy();options[ci]=option
                    cutoffs=current['thresholds'].copy();cutoffs[ci]=float(th[ix])
                    candidates.append(dict(indices=options,thresholds=cutoffs,point=scalar(m,ix)))
                current=max(candidates,key=key)
            trace.append(dict(stage='per_class',order=order,sweep=sweep+1,selected=current))
            progress('class_search',sweep=sweep+1,score=current['point']['score'])
            if (current['indices'],current['thresholds'])==before:break
        class_winners.append(current)
    selected=max(class_winners,key=key)
    assert selected['point']['score']>=global_best['point']['score']>=refit['point']['score']-1e-10
    return dict(selected=selected,global_best=global_best,refit=refit,fixed=fixed,trace=trace,
        global_configurations=len(tested),distinct_global_thresholds=len(thresholds),global_candidates=list(tested.values()))

def filtered(rows,thresholds):return [r for r in rows if r['score']>=thresholds[r['category_id']-1]]

def verify_metric(point,metric):
    for k in ('tp','fp','score','ap50','precision','recall'):assert abs(point[k]-metric[k])<1e-9,(k,point[k],metric[k])
