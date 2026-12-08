"""Actual detector, GT isolation, extra-loss gradients and strict inference load."""
import gc
import torch
from rfdetr.training import RFDETRModelModule
from rfdetr.training.module_model import _namespace_from_configs, get_param_dict
from rfdetr.utilities.tensors import NestedTensor
from support import RUN, CONFIG, configs, save
from module import build_module
from group_dn import DenoisingForward, inference_state
from query_contrastive import features_forward


def main():
    torch.set_num_threads(4)
    torch.manual_seed(159)
    mc, tc = configs()
    module = build_module(mc, tc, RUN/'dn_admission').cuda()
    model = module.model.train()
    criterion = module.criterion.cuda()
    optimizer_parameters = get_param_dict(_namespace_from_configs(mc, tc), model)
    ids = {id(p) for group in optimizer_parameters for p in group['params']}
    assert id(model.dn_label_embed.weight) in ids
    samples = NestedTensor(torch.randn(2, 3, 448, 448, device='cuda'),
                           torch.zeros(2, 448, 448, dtype=torch.bool, device='cuda'))
    targets = [dict(labels=torch.empty(0,dtype=torch.long,device='cuda'),boxes=torch.empty(0,4,device='cuda')),
               dict(labels=torch.arange(9,device='cuda'),
                    boxes=torch.tensor([[.45,.55,.2,.15]],device='cuda').repeat(9,1))]
    def forward(seed, truth):
        torch.manual_seed(seed)
        with DenoisingForward(model,truth,CONFIG['denoising']) as dn:
            with torch.autocast('cuda',dtype=torch.bfloat16):
                output,features=features_forward(model,samples,truth)
        return output,features,dn
    first,features,dn = forward(159,targets)
    assert first['pred_logits'].shape[:2] == (2,3900)
    assert all(x['pred_logits'].shape[:2] == (2,3900) for x in first['aux_outputs'])
    leak = torch.autograd.grad(first['pred_logits'].float().sum(),model.dn_label_embed.weight,
                               retain_graph=True,allow_unused=True)[0]
    assert leak is None or torch.count_nonzero(leak)==0
    loss,detail=dn.loss(criterion,features)
    assert detail['dn_targets']==13*2*8 and detail['dn_queries_per_group']==16
    assert torch.isfinite(loss) and loss>0
    loss.backward()
    gradient=model.dn_label_embed.weight.grad
    assert gradient is not None and torch.isfinite(gradient).all() and gradient.abs().sum()>0
    assert all(torch.isfinite(p.grad).all() for p in model.parameters() if p.grad is not None)
    regular = {k:v.detach().clone() for k,v in first.items() if torch.is_tensor(v)}
    del first,features,dn,loss;model.zero_grad(set_to_none=True);gc.collect()
    # Change labels/boxes, holding the image, GT count and stochastic model path fixed.
    changed=[targets[0],dict(labels=(targets[1]['labels']+1)%9,boxes=targets[1]['boxes']*.8)]
    with torch.no_grad():
        second,_,_ = forward(159,changed)
    delta={k:float((regular[k]-second[k]).abs().max()) for k in regular}
    assert max(delta.values())==0,delta
    del second,regular
    empty=[targets[0],targets[0]]
    out,feat,ctx=forward(159,empty)
    zero,empty_detail=ctx.loss(criterion,feat)
    assert empty_detail['dn_targets']==0 and float(zero)==0 and torch.isfinite(zero)
    del out,feat,ctx,zero
    model.eval()
    with torch.no_grad(),torch.autocast('cuda',dtype=torch.bfloat16):
        expected=model(samples)
    original=RFDETRModelModule(mc,tc).model.cuda().eval()
    original.load_state_dict(inference_state(model),strict=True)
    with torch.no_grad(),torch.autocast('cuda',dtype=torch.bfloat16):
        actual=original(samples)
    assert all(torch.equal(expected[k],actual[k]) for k in ('pred_logits','pred_boxes'))
    assert not model.transformer.decoder._forward_hooks and not model.transformer.decoder._forward_pre_hooks
    save(RUN/'dn_admission.json',dict(status='passed',regular_output_gt_change_delta=delta,
        regular_loss_label_embedding_gradient_zero=True,denoising_gradient_finite_nonzero=True,
        train_only_embedding_in_optimizer=True,pure_inference_strict_load_exact=True,
        empty_batch_zero=True,mixed_empty_padded_positions_excluded=True,max_selected_targets=8,
        detail=detail,quality_claim=False))


if __name__=='__main__':main()
