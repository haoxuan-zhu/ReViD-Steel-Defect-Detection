"""Frozen 035 class view policy, WBF and flip-median scoring."""
from ensemble_boxes_wbf import weighted_boxes_fusion
from fusion import fused
from flip_agreement import adjust

def postprocess(raw,name,size,config):
    policies=config['class_view_policies'];chosen=config['selected']
    filtered=[r for r in raw if policies[r['category_id']-1]==0 or
              (not r['view_id'].startswith('gamma') if policies[r['category_id']-1]==1 else not r['view_id'].startswith('tile'))]
    rows=[]
    for idx in sorted(set(chosen['indices'])):
        merged=adjust(filtered,fused(filtered,{name:size},config['grid'][idx],weighted_boxes_fusion))
        rows.extend(r for r in merged if chosen['indices'][r['category_id']-1]==idx and r['score']>=chosen['thresholds'][r['category_id']-1])
    return sorted(rows,key=lambda r:(r['image_id'],r['category_id'],-r['score'],*r['bbox']))

def export_rows(rows,filename,size,classes):
    result=[];w,h=size
    for r in rows:
        x,y,bw,bh=r['bbox'];x2=min(w,x+bw);y2=min(h,y+bh)
        assert 0<=x<x2<=w and 0<=y<y2<=h
        result.append(dict(image_id=filename,category_name=classes[r['category_id']-1],bbox=[x,y,x2,y2],score=r['score']))
    return result
