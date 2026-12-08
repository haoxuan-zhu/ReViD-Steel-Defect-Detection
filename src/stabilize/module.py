"""GT-aware context transfer; inference architecture is unchanged."""
import os
import torch
from rfdetr.training import RFDETRModelModule
from support import RUN,CONFIG,save,sha,WEIGHT
from robust import perturb
from query_contrastive import QueryMemory,features_forward
from group_dn import DenoisingForward
from context_consistency import context_batch,paired_loss

def fp32(value):
    if torch.is_tensor(value):return value.float() if value.is_floating_point() else value
    if isinstance(value,dict):return {k:fp32(v) for k,v in value.items()}
    if isinstance(value,(list,tuple)):return type(value)(fp32(v) for v in value)
    return value

class QueryContrastiveModule(RFDETRModelModule):
    def __init__(self,mc,tc):
        super().__init__(mc,tc);cfg=CONFIG['query_contrastive']
        self.query_memory=QueryMemory(cfg['classes'],cfg['queue_per_class'],self.model.class_embed.in_features,cfg['temperature'])
        self.model.dn_label_embed=torch.nn.Embedding(CONFIG['denoising']['classes'],self.model.class_embed.in_features)
        torch.nn.init.normal_(self.model.dn_label_embed.weight,std=1.)

    def training_step(self,batch,batch_idx):
        samples,targets=batch
        teacher=self._resolve_eval_model();assert teacher is not self.model
        teacher.eval().requires_grad_(False)
        contexts,_=context_batch(targets)
        with torch.no_grad():teacher_outputs,teacher_features=features_forward(teacher,contexts)
        del contexts
        strong,modes=perturb(samples)
        with DenoisingForward(self.model,targets,CONFIG['denoising']) as dn:
            outputs,features=features_forward(self.model,strong,targets)
        with torch.autocast('cuda',enabled=False):
            losses=self.criterion(fp32(outputs),targets)
            supervised=torch.stack([v*self.criterion.weight_dict[k] for k,v in losses.items() if k in self.criterion.weight_dict]).sum()
            extra,contrast,detail=paired_loss(self.query_memory,outputs,teacher_outputs,features,teacher_features,targets,
                self.criterion.matcher,self.model_config.group_detr,CONFIG['context_consistency'])
            denoising,dn_detail=dn.loss(self.criterion,features)
        ramp=min(1.,self.current_epoch+(batch_idx+1)/self.trainer.num_training_batches)
        weight=CONFIG['query_contrastive']['weight']
        context_weight=CONFIG['context_consistency'].get('loss_weight',1.0)
        loss=supervised+ramp*(context_weight*extra+weight*contrast+CONFIG['denoising']['weight']*denoising)
        assert torch.isfinite(loss)
        if batch_idx==0:self._context_totals=dict(batches=0,accepted_teacher=0,cropped_images=0)
        self._context_totals['batches']+=1
        for key in ('accepted_teacher','cropped_images'):self._context_totals[key]+=detail[key]
        self.log('train/loss',loss.detach(),on_step=False,on_epoch=True,batch_size=len(targets),sync_dist=True)
        if batch_idx%10==0:
            save(RUN/('ddp_admission' if os.getenv('STEEL_RF_ADMISSION')=='1' else 'training')/f'contrast_rank{self.global_rank}.json',
                dict(epoch=self.current_epoch+1,batch=batch_idx+1,global_step=self.global_step,supervised=float(supervised.detach()),
                     consistency=float(extra.detach()),contrast=float(contrast.detach()),contrast_weight=weight,context_weight=context_weight,weighted_consistency=float((context_weight*extra).detach()),
                     ramp=ramp,modes=modes,denoising=float(denoising.detach()),totals=self._context_totals,**detail,**dn_detail))
        return loss

def build_module(mc,tc,out):
    assert sha(WEIGHT)==CONFIG['initialization']['sha256']
    module=QueryContrastiveModule(mc,tc)
    checkpoint=torch.load(WEIGHT,map_location='cpu',weights_only=False)
    result=module.model.load_state_dict(checkpoint['model'],strict=False)
    assert result.missing_keys==['dn_label_embed.weight'] and not result.unexpected_keys
    save(out/('load.rank'+os.getenv('LOCAL_RANK','0')+'.json'),dict(status='passed',detector_state_exact=True,
        new_training_only_parameters=result.missing_keys,source_sha256=sha(WEIGHT),epoch=checkpoint.get('epoch')))
    return module
