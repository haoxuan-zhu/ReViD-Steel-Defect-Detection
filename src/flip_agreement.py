"""Robust family support requires agreement of at least two distinct flips."""
import math
from collections import defaultdict
import numpy as np
from agreement import family


def adjust(raw,fused,floor=.25,overlap=.7):
    assert 0<floor<=1 and 0<overlap<=1
    if floor==1:return [dict(r) for r in fused]
    pools=defaultdict(list)
    for row in raw:
        flip=row['view_id'].rsplit('/',1)[-1];assert flip in ('I','H','V')
        x,y,w,h=row['bbox'];assert w>0 and h>0
        pools[(row['category_id'],family(row['view_id']),flip)].append([x,y,x+w,y+h,row['score']])
    pools={k:np.asarray(v,dtype=np.float64) for k,v in pools.items()}
    result=[]
    for category in range(1,10):
        rows=[r for r in fused if r['category_id']==category]
        for start in range(0,len(rows),64):
            chunk=rows[start:start+64];a=np.array([r['bbox'] for r in chunk],dtype=np.float64);a[:,2:]+=a[:,:2]
            aa=(a[:,2:]-a[:,:2]).prod(axis=1);support=np.zeros((len(chunk),3,3))
            for fi,group in enumerate(('whole','photometric','tiles')):
                for vi,flip in enumerate(('I','H','V')):
                    b=pools.get((category,group,flip))
                    if b is None:continue
                    inter=np.maximum(0,np.minimum(a[:,None,2:],b[None,:,2:4])-np.maximum(a[:,None,:2],b[None,:,:2])).prod(axis=2)
                    union=aa[:,None]+(b[:,2:4]-b[:,:2]).prod(axis=1)[None,:]-inter
                    iou=inter/np.maximum(union,1e-12)
                    support[:,fi,vi]=np.where(iou>=overlap,b[None,:,4],0.).max(axis=1)
            robust=np.median(support,axis=2)
            second=np.sort(robust,axis=1)[:,1]
            for row,value in zip(chunk,second):
                score=round(row['score']*(floor+(1-floor)*math.sqrt(min(1.,float(value)/row['score']))),8)
                assert 0<score<=row['score']+1e-8
                result.append(dict(row,score=score))
    return sorted(result,key=lambda r:(r['image_id'],r['category_id'],-r['score'],*r['bbox']))


def probe():
    def row(score,view,category=1,x=10.):
        return dict(image_id='probe',category_id=category,bbox=[x,10.,20.,20.],score=score,view_id=view)
    original=[{k:v for k,v in row(.8,'whole/I').items() if k!='view_id'}]
    single=[row(.8,'whole/I'),row(.4,'gamma0.7/I')]
    assert adjust(single,original,floor=1)==original
    assert adjust(single*9,original)[0]['score']==.2
    pairs=single+[row(.8,'whole/H'),row(.4,'gamma1.4/H')]
    expected=round(.8*(.25+.75*math.sqrt(.4/.8)),8)
    assert adjust(pairs,original)[0]['score']==expected
    assert adjust(pairs+single*9,original)==adjust(list(reversed(pairs)),original)
    assert adjust([row(.8,'whole/I'),row(.8,'whole/H'),row(.8,'tile0_0/I',category=2),row(.8,'tile0_0/V',category=2)],original)[0]['score']==.2
    assert adjust([],[])==[]
