import warnings
import numpy as np
def fused(raw,sizes,iou,fn):
    if not raw:return []
    name=raw[0]['image_id'];w,h=sizes[name];bb=[];ss=[];ll=[]
    for r in raw:
        assert r['image_id']==name and 1<=r['category_id']<=9
        x,y,bw,bh=r['bbox'];assert min(x,y)>=-.01 and x+bw<=w+.01 and y+bh<=h+.01
        bb.append([max(0,x)/w,max(0,y)/h,min(w,x+bw)/w,min(h,y+bh)/h]);ss.append(r['score']);ll.append(r['category_id'])
    with warnings.catch_warnings():
        warnings.simplefilter('error')
        boxes,scores,labels=fn([bb],[ss],[ll],weights=[1.],iou_thr=iou,skip_box_thr=0.,conf_type='max',allows_overflow=False)
    result=[]
    for b,s,c in zip(boxes,scores,labels):
        assert np.isfinite(b).all() and np.all(b>=-1e-5) and np.all(b<=1+1e-5) and 0<s<=1
        b=np.clip(b,0,1);x,y,x2,y2=[round(float(a)*z,3) for a,z in zip(b,(w,h,w,h))]
        if x2>x and y2>y:result.append(dict(image_id=name,category_id=int(c),bbox=[x,y,round(x2-x,3),round(y2-y,3)],score=round(float(s),8)))
    return sorted(result,key=lambda r:(r['image_id'],r['category_id'],-r['score'],*r['bbox']))
