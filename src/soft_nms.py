"""Independent Gaussian Soft-NMS; continuous xywh boxes, no confidence floor.

Mechanism: Bodla et al., ICCV 2017, https://arxiv.org/abs/1704.04503.
This implements the formula for the project's floating-point coordinate contract.
"""
from collections import defaultdict
import math
import numpy as np


def key(row):
    return (row['image_id'], row['category_id'], -row['score'], *row['bbox'])


def gaussian(rows):
    groups=defaultdict(list)
    for row in rows:
        assert math.isfinite(row['score']) and 0 < row['score'] <= 1
        assert len(row['bbox'])==4 and all(math.isfinite(x) for x in row['bbox'])
        assert row['bbox'][2]>0 and row['bbox'][3]>0
        groups[row['image_id'],row['category_id']].append(row)
    result=[]
    for group in sorted(groups):
        items=sorted(groups[group],key=key)
        boxes=np.asarray([r['bbox'] for r in items],dtype=np.float64)
        lo=boxes[:,:2];hi=lo+boxes[:,2:];area=boxes[:,2]*boxes[:,3]
        score=np.asarray([r['score'] for r in items],dtype=np.float64)
        active=np.arange(len(items))
        while len(active):
            selected=int(np.argmax(score[active]));i=int(active[selected])
            if score[i]<=0:break
            result.append(dict(items[i],score=float(score[i])))
            active=np.delete(active,selected)
            if not len(active):break
            ext=np.maximum(0.,np.minimum(hi[active],hi[i])-np.maximum(lo[active],lo[i]))
            intersection=ext[:,0]*ext[:,1]
            overlap=intersection/(area[active]+area[i]-intersection)
            score[active]*=np.exp(-(overlap**2)/.5)
            active=active[score[active]>0]
    return sorted(result,key=key)


def scalar_reference(rows):
    """Separately calculated scalar IoU/decay for qualification only."""
    result=[];groups=defaultdict(list)
    for row in rows:groups[row['image_id'],row['category_id']].append(row)
    for group in sorted(groups):
        pending=[(i,dict(r)) for i,r in enumerate(sorted(groups[group],key=key))]
        while pending:
            pending.sort(key=lambda t:(-t[1]['score'],t[0]))
            _,winner=pending.pop(0)
            if winner['score']<=0:break
            result.append(winner)
            x,y,w,h=winner['bbox']
            for _,row in pending:
                xx,yy,ww,hh=row['bbox']
                a=max(0.,min(x+w,xx+ww)-max(x,xx))*max(0.,min(y+h,yy+hh)-max(y,yy))
                iou=a/(w*h+ww*hh-a)
                row['score']*=math.exp(-iou*iou/.5)
            pending=[p for p in pending if p[1]['score']>0]
    return sorted(result,key=key)
