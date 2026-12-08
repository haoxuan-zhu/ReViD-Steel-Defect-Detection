"""Align teacher/student through labelled GT identity, never through query number."""
import torch
import torch.nn.functional as F
from rfdetr.utilities import box_ops
from rfdetr.utilities.tensors import nested_tensor_from_tensor_list


def context_batch(targets):
    contexts=[x['context'] for x in targets]
    return nested_tensor_from_tensor_list([x['image'] for x in contexts]),[dict(labels=x['labels'],boxes=x['boxes']) for x in contexts]


def project(boxes,window):
    xy=box_ops.box_cxcywh_to_xyxy(boxes)
    offset=window[:2].repeat(2);scale=window[2:].repeat(2)
    xy=((xy-offset)/scale).clamp(0,1)
    return box_ops.box_xyxy_to_cxcywh(xy)


def paired_loss(memory,student,teacher,sfeatures,tfeatures,targets,matcher,groups,cfg):
    device=sfeatures.device
    s={k:student[k].float() for k in ('pred_logits','pred_boxes')}
    t={k:teacher[k].float().detach() for k in ('pred_logits','pred_boxes')}
    context_targets=[dict(labels=x['context']['labels'],boxes=x['context']['boxes']) for x in targets]
    with torch.no_grad():
        si=matcher({k:v.detach() for k,v in s.items()},targets,group_detr=groups)
        ti=matcher(t,context_targets,group_detr=1)
    cls=[];box=[];anchors=[];anchor_labels=[];keys=[];key_labels=[]
    accepted=cropped=0
    for batch,((sq,sg),(tq,tg)) in enumerate(zip(si,ti)):
        sq,sg,tq,tg=[x.to(device) for x in (sq,sg,tq,tg)]
        truth=targets[batch];ctx=truth['context'];n=len(truth['labels'])
        cropped+=int(not torch.equal(ctx['window'],ctx['window'].new_tensor([0,0,1,1])))
        if not n:continue
        assert len(tg)==len(ctx['labels'])
        lookup=torch.full((len(ctx['labels']),),-1,device=device,dtype=torch.long);lookup[tg]=tq
        matched=lookup[ctx['gt_ids']];assert (matched>=0).all()
        original=t['pred_boxes'][batch,matched];gt=ctx['boxes'][ctx['gt_ids']]
        projected=project(original,ctx['window'])
        logits=t['pred_logits'][batch,matched]
        with torch.no_grad():
            iou,_=box_ops.elementwise_box_iou(box_ops.box_cxcywh_to_xyxy(original),box_ops.box_cxcywh_to_xyxy(gt))
            piou,_=box_ops.elementwise_box_iou(box_ops.box_cxcywh_to_xyxy(projected),box_ops.box_cxcywh_to_xyxy(truth['boxes']))
            valid=(ctx['visibility']>=cfg['gt_visibility_gate'])&(iou>=cfg['teacher_iou_gate'])&(piou>=cfg['projected_iou_gate'])&(logits.argmax(-1)==truth['labels'])
        keys.append(tfeatures[batch,matched[valid]]);key_labels.append(truth['labels'][valid])
        anchors.append(sfeatures[batch,sq]);anchor_labels.append(truth['labels'][sg])
        keep=valid[sg]
        if keep.any():
            prediction=s['pred_logits'][batch,sq[keep]];p=logits[sg[keep]].sigmoid().clamp(1e-6,1-1e-6)
            kl=F.binary_cross_entropy_with_logits(prediction,p,reduction='none')+p*p.log()+(1-p)*(1-p).log()
            cls.append(kl.mean(-1));box.append(F.smooth_l1_loss(s['pred_boxes'][batch,sq[keep]],projected[sg[keep]],reduction='none').mean(-1))
            accepted+=int(keep.sum())
    zero=s['pred_logits'].sum()*0+s['pred_boxes'].sum()*0
    lc=torch.cat(cls).mean() if cls else zero;lb=torch.cat(box).mean() if box else zero
    empty=torch.empty(0,device=device,dtype=torch.long)
    kt=torch.cat(keys) if keys else tfeatures.reshape(-1,tfeatures.shape[-1])[:0]
    memory.insert(kt,torch.cat(key_labels) if key_labels else empty)
    at=torch.cat(anchors) if anchors else sfeatures.reshape(-1,sfeatures.shape[-1])[:0]
    contrast=memory.loss(at,torch.cat(anchor_labels) if anchor_labels else empty)
    loss=.5*lc+5*lb
    assert torch.isfinite(loss) and torch.isfinite(contrast)
    return loss,contrast,dict(accepted=accepted,accepted_teacher=len(kt),anchors=len(at),cropped_images=cropped,
        class_kl=float(lc.detach()),box_smooth_l1=float(lb.detach()),queue_counts=memory.counts.tolist(),classes_active=int((memory.counts>0).sum()))
