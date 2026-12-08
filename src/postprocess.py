"""Nine-class frozen postprocessing for one detector."""
from ensemble_boxes_wbf import weighted_boxes_fusion
from fusion import fused
from flip_agreement import adjust
from soft_nms import gaussian
KEY=lambda r:(r['image_id'],r['category_id'],-r['score'],*r['bbox'])
def keep(view,policy,mask):
 if policy==1 and view.startswith('gamma'):return False
 if policy==2 and view.startswith('tile'):return False
 if mask=='no_clahe' and view.startswith('gamma_clahe'):return False
 if mask=='no_dark_gamma' and view.startswith('gamma0.7'):return False
 if mask=='no_bright_gamma' and view.startswith('gamma1.4'):return False
 if mask=='geometric_only' and view.startswith('gamma'):return False
 if mask=='no_highres' and view.startswith('whole/3024/'):return False
 if mask not in ('all','no_clahe','no_dark_gamma','no_bright_gamma','geometric_only','no_highres'):raise ValueError(mask)
 return True
def postprocess(raw,name,size,config):
 assert len(config['classes'])==len(config['selected']['indices'])==9
 out=[]
 for ci,op in enumerate(config['selected']['indices'],1):
  rows=[r for r in raw if r['category_id']==ci and keep(r['view_id'],config['class_view_policies'][ci-1],config['class_view_masks'][ci-1])]
  opt=config['support_options'][op]
  rows2=fused(rows,{name:size},opt['iou'],weighted_boxes_fusion)
  rows2=adjust(rows,rows2,floor=opt['floor'],overlap=config['class_support_overlaps'][ci-1])
  if config['class_soft_nms'][ci-1]:rows2=gaussian(rows2)
  out.extend(r for r in rows2 if r['score']>=config['selected']['thresholds'][ci-1])
 return sorted(out,key=KEY)
def export_rows(rows,filename,size,classes):
 out=[];w,h=size
 for r in rows:
  x,y,bw,bh=r['bbox'];x2=min(w,x+bw);y2=min(h,y+bh)
  assert 0<=x<x2<=w and 0<=y<y2<=h
  out.append(dict(image_id=filename,category_name=classes[r['category_id']-1],bbox=[x,y,x2,y2],score=r['score']))
 return out
