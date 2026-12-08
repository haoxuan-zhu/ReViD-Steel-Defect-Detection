"""Remote real detector gradients and paired transform/visibility qualification."""
import os,random
import numpy as np
import torch
from PIL import Image
from rfdetr.utilities.tensors import NestedTensor
from support import RUN,CONFIG,configs,save,read
from data import SteelTransform
from module import build_module
from query_contrastive import features_forward
from context_consistency import project,paired_loss

def main():
    torch.set_num_threads(4);torch.manual_seed(170);random.seed(170)
    geometry=[]
    # All flip/crop decisions are exercised through the production transform.
    for shape in [(3024,2048),(2048,3024),(1512,1024)]:
        w,h=shape
        image=Image.fromarray(np.random.default_rng(170).integers(0,256,(h,w,3),dtype=np.uint8))
        for _ in range(12):
            boxes=torch.tensor([[0.,0.,w*.2,h*.2],[w*.3,h*.3,w*.6,h*.7],[w*.8,h*.7,w,h]])
            labels=torch.tensor([0,1,2]);target=dict(boxes=boxes,labels=labels,area=(boxes[:,2]-boxes[:,0])*(boxes[:,3]-boxes[:,1]),iscrowd=torch.zeros(3,dtype=torch.int64),orig_size=torch.tensor([h,w]),image_id=torch.tensor([1]))
            _,out=SteelTransform(True)(image,target);ctx=out['context']
            expected=project(ctx['boxes'][ctx['gt_ids']],ctx['window'])
            error=float((expected-out['boxes']).abs().max()) if len(expected) else 0.
            assert error<1e-6 and torch.equal(ctx['labels'][ctx['gt_ids']],out['labels'])
            assert ((ctx['visibility']>0)&(ctx['visibility']<=1+1e-6)).all()
            geometry.append(error)
    identity=torch.tensor([[.5,.6,.2,.1]])
    assert torch.allclose(project(identity,torch.tensor([0.,0.,1.,1.])),identity,atol=1e-6)
    mc,tc=configs();module=build_module(mc,tc,RUN/'context_admission').cuda();module.model.train()
    module.criterion.cuda();module.query_memory.cuda()
    samples=NestedTensor(torch.randn(2,3,448,448,device='cuda'),torch.zeros(2,448,448,dtype=torch.bool,device='cuda'))
    full=torch.tensor([[.1,.1,.1,.1],[.5,.5,.2,.2],[.78,.6,.3,.3]],device='cuda')
    window=torch.tensor([.2,.2,.6,.6],device='cuda')
    empty=dict(labels=torch.empty(0,dtype=torch.long,device='cuda'),boxes=torch.empty(0,4,device='cuda'))
    targets=[dict(**empty,context=dict(**empty,gt_ids=torch.empty(0,dtype=torch.long,device='cuda'),visibility=torch.empty(0,device='cuda'),window=window)),
        dict(labels=torch.tensor([1,2],device='cuda'),boxes=project(full[1:],window),context=dict(labels=torch.arange(3,device='cuda'),boxes=full,gt_ids=torch.tensor([1,2],device='cuda'),visibility=torch.tensor([1.,.17/.3],device='cuda'),window=window))]
    with torch.autocast('cuda',dtype=torch.bfloat16):out,features=features_forward(module.model,samples)
    # Synthetic teacher makes gating deterministic while student outputs/gradients come from the actual detector.
    teacher={'pred_logits':torch.full((2,300,10),-15.,device='cuda'),'pred_boxes':torch.full((2,300,4),.1,device='cuda')}
    teacher['pred_boxes'][1,:3]=full
    for i in range(3):teacher['pred_logits'][1,i,i]=15.
    tf=torch.randn(2,300,features.shape[-1],device='cuda')
    loss,contrast,detail=paired_loss(module.query_memory,out,teacher,features,tf,targets,module.criterion.matcher,13,CONFIG['context_consistency'])
    assert detail['accepted']==13 and detail['accepted_teacher']==1,detail
    assert torch.isfinite(loss) and loss>0
    loss.backward()
    gradients=[p.grad for p in module.model.parameters() if p.grad is not None]
    assert gradients and all(torch.isfinite(g).all() for g in gradients) and sum(float(g.abs().sum()) for g in gradients)>0
    fake=dict(pred_logits=torch.zeros(2,300,10,device='cuda',requires_grad=True),pred_boxes=torch.zeros(2,300,4,device='cuda',requires_grad=True))
    z,_,d=paired_loss(module.query_memory,fake,teacher,tf,tf,[targets[0],targets[0]],module.criterion.matcher,1,CONFIG['context_consistency'])
    assert float(z)==0 and d['accepted']==0
    save(RUN/'context_admission.json',dict(status='passed',geometry_cases=len(geometry),maximum_gt_projection_error=max(geometry),
        actual_detector_gradient_finite_nonzero=True,teacher_synthetic_for_gradient_test=True,teacher_gt_identity=True,
        partial_visibility_excluded=True,empty_batch_zero=True,identity_mapping_passed=True,detail=detail,quality_claim=False))
if __name__=='__main__':main()
