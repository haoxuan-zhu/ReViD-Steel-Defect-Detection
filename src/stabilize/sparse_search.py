"""Exact per-class search with bounded process admission and sparse events."""
import concurrent.futures as cf
import multiprocessing as mp
import sys
from pathlib import Path
import numpy as np
from support import save,sha
from tta_selection import _prefix_job,point,scalar,best_index
from native_metrics import ROUND2_CLASSES


def prefix_job(job):
    work,directory=job;op,ci,th,values=_prefix_job(work)
    if th is None:th=np.array([1.00000001,0.]);values=np.zeros((2,3))
    dest=Path(directory)/f'option{op:02d}.class{ci}.npz'
    with dest.open('xb') as f:np.savez_compressed(f,thresholds=th,values=values)
    return dict(option=op,ci=ci,path=str(dest),sha256=sha(dest),events=len(th))


def search(ds,options,seed,folder,progress):
    directory=folder/'curves';directory.mkdir(exist_ok=False)
    counts={(op,ci):sum(r['category_id']==ci+1 for r in rows) for op,rows in enumerate(options) for ci in range(9)}
    def make_job(key):
        op,ci=key;cat=ROUND2_CLASSES[ci]
        return ((op,ci,cat,[g for g in ds['gts'] if g.category==cat],
            [r for r in options[op] if r['category_id']==ci+1],ds['sizes']),str(directory))
    receipts=[]
    import os
    workers=min(16,len(os.sched_getaffinity(0)))
    with cf.ProcessPoolExecutor(max_workers=workers,mp_context=mp.get_context('spawn')) as pool:
        keys=sorted(counts,key=lambda k:-counts[k])
        # Bound queued serialized arrays; each worker holds only one class/IoU job.
        active={}
        while keys or active:
            while keys and len(active)<workers:
                key=keys.pop(0);active[pool.submit(prefix_job,make_job(key))]=key
            done,_=cf.wait(active,return_when=cf.FIRST_COMPLETED)
            for f in done:
                receipts.append(f.result());del active[f]
                progress('prefix_tables',completed=len(receipts),total=len(options)*9,active=len(active))
    assert {(r['option'],r['ci']) for r in receipts}=={(op,ci) for op in range(len(options)) for ci in range(9)}
    save(folder/'curve_receipts.json',receipts);curves={}
    for r in receipts:
        p=Path(r['path']);assert sha(p)==r['sha256']
        with np.load(p,allow_pickle=False) as v:curves[r['option'],r['ci']]=(v['thresholds'].copy(),v['values'].copy())
    assert len(curves)==len(options)*9
    def value(op,ci,threshold):
        th,v=curves[op,ci];ix=int(np.searchsorted(-th,-threshold,side='right')-1)
        return v[ix] if ix>=0 else np.zeros(3)
    def evaluate(indices,thresholds):
        total=sum((value(indices[ci],ci,thresholds[ci]) for ci in range(9)),np.zeros(3))
        return dict(indices=indices.copy(),thresholds=thresholds.copy(),point=scalar(point(total[None,:],len(ds['gts'])),0))
    seeds=[evaluate(seed['indices'].copy(),seed['thresholds']),evaluate([0]*9,[.001]*9)]
    baseline=seeds[0]['indices']
    def rank(candidate):
        m=candidate['point']
        return (m['score'],m['ap50'],m['recall'],m['precision'],
            -sum(a!=b for a,b in zip(candidate['indices'],baseline)),sum(candidate['thresholds']),
            tuple(-i for i in candidate['indices']),tuple(candidate['thresholds']))
    winners=list(seeds);trace=[]
    for si,seed in enumerate(seeds):
        for order in (list(range(9)),list(reversed(range(9)))):
            current=seed
            for sweep in range(8):
                before=(current['indices'],current['thresholds'])
                for ci in order:
                    total=sum((value(current['indices'][cj],cj,current['thresholds'][cj]) for cj in range(9) if cj!=ci),np.zeros(3))
                    candidates=[current]
                    for op in range(len(options)):
                        th,v=curves[op,ci];th=np.r_[1.00000001,th];v=np.vstack((np.zeros(3),v))
                        m=point(total+v,len(ds['gts']));ix=best_index(m)
                        ii=current['indices'].copy();ii[ci]=op
                        tt=current['thresholds'].copy();tt[ci]=float(th[ix])
                        candidates.append(dict(indices=ii,thresholds=tt,point=scalar(m,ix)))
                    current=max(candidates,key=rank)
                trace.append(dict(seed=si,order=order,sweep=sweep+1,selected=current))
                progress('class_search',seed=si,order=order,sweep=sweep+1,score=current['point']['score'])
                if (current['indices'],current['thresholds'])==before:break
            winners.append(current)
    chosen=max(winners,key=rank)
    assert chosen['point']['score']>=max(s['point']['score'] for s in seeds)
    return dict(selected=chosen,seeds=seeds,trace=trace,curves=len(curves),thresholds='all exact per-class events')
