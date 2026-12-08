"""Supervised-train-only photometric consistency; align queries through GT IDs."""
# 模块说明：仅用训练标注约束光度扰动前后的预测一致性；不从无标签区域生成负样本。
import math
import torch
import torch.nn.functional as F
from rfdetr.utilities.tensors import NestedTensor
from rfdetr.utilities import box_ops

# 在反归一化像素上做恒等、Gamma、对比度或平滑光照扰动；维持 padding mask 和几何位置。
def perturb(samples, forced_mode=None):
    x=samples.tensors;mask=samples.mask
    mean=x.new_tensor([.485,.456,.406])[None,:,None,None]
    std=x.new_tensor([.229,.224,.225])[None,:,None,None]
    pixels=(x*std+mean).clamp(0,1);result=[];modes=[]
    for i,image in enumerate(pixels):
        mode=int(torch.randint(4,(),device=x.device)) if forced_mode is None else forced_mode
        if mode==0:y=image
        elif mode==1:
            gamma=.7+.7*torch.rand((),device=x.device);y=image.pow(gamma)
        elif mode==2:
            valid=(~mask[i]).to(image.dtype) if mask is not None else torch.ones_like(image[0])
            center=(image*valid).sum((1,2),keepdim=True)/valid.sum().clamp_min(1)
            contrast=.8+.4*torch.rand((),device=x.device);y=(image-center)*contrast+center
        elif mode==3:
            horizontal=bool(torch.randint(2,(),device=x.device))
            n=image.shape[2] if horizontal else image.shape[1]
            coord=torch.linspace(-1,1,n,device=x.device,dtype=x.dtype)
            amplitude=.12*(2*torch.rand((),device=x.device)-1)
            field=amplitude*torch.sin(math.pi*coord+2*math.pi*torch.rand((),device=x.device))
            field=field[None,None,:] if horizontal else field[None,:,None]
            y=image+field
        else:raise ValueError(mode)
        result.append(y.clamp(0,1));modes.append(mode)
    y=(torch.stack(result)-mean)/std
    if mask is not None:y=torch.where(mask[:,None],x,y)
    assert torch.isfinite(y).all() and y.shape==x.shape
    return NestedTensor(y,mask),modes

# 教师和学生各自匹配 GT，再经 GT 编号对齐查询；只接受类别正确且 IoU>=0.5 的教师框。
def consistency(student,teacher,targets,matcher,groups):
    s={k:student[k].float() for k in ('pred_logits','pred_boxes')}
    t={k:teacher[k].float().detach() for k in ('pred_logits','pred_boxes')}
    with torch.no_grad():
        si=matcher({k:v.detach() for k,v in s.items()},targets,group_detr=groups)
        ti=matcher(t,targets,group_detr=1)
    cls=[];boxes=[];accepted=0
    for batch,((sq,sg),(tq,tg)) in enumerate(zip(si,ti)):
        if not len(tg):continue
        sq,sg,tq,tg=[v.to(s['pred_logits'].device) for v in (sq,sg,tq,tg)]
        lookup=torch.full((len(targets[batch]['labels']),),-1,dtype=torch.long,device=sq.device)
        lookup[tg]=tq;matched=lookup[sg];assert (matched>=0).all()
        teacher_boxes=t['pred_boxes'][batch,matched]
        gt_boxes=targets[batch]['boxes'][sg]
        iou,_=box_ops.elementwise_box_iou(box_ops.box_cxcywh_to_xyxy(teacher_boxes),box_ops.box_cxcywh_to_xyxy(gt_boxes))
        teacher_logits=t['pred_logits'][batch,matched];labels=targets[batch]['labels'][sg]
        keep=(iou>=.5)&(teacher_logits.argmax(-1)==labels)
        if not keep.any():continue
        a=s['pred_logits'][batch,sq[keep]];p=teacher_logits[keep].sigmoid().clamp(1e-6,1-1e-6)
        kl=F.binary_cross_entropy_with_logits(a,p,reduction='none')+p*p.log()+(1-p)*(1-p).log()
        cls.append(kl.mean(-1));boxes.append(F.smooth_l1_loss(s['pred_boxes'][batch,sq[keep]],teacher_boxes[keep],reduction='none').mean(-1))
        accepted+=int(keep.sum())
    zero=s['pred_logits'].sum()*0+s['pred_boxes'].sum()*0
    lc=torch.cat(cls).mean() if cls else zero;lb=torch.cat(boxes).mean() if boxes else zero
    assert torch.isfinite(lc) and torch.isfinite(lb)
    return .5*lc+5*lb,dict(accepted=accepted,class_kl=float(lc.detach()),box_smooth_l1=float(lb.detach()))
