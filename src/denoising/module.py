"""Detection and photometric consistency with supervised query contrastive learning."""
# 模块说明：最终训练阶段联合检测、一致性、查询对比和正样本去噪损失；新增嵌入只参与训练。
import os
import torch
from rfdetr.training import RFDETRModelModule
from support import RUN,CONFIG,save,sha,WEIGHT
from robust import perturb,consistency
from query_contrastive import QueryMemory,features_forward,query_loss
from group_dn import DenoisingForward

def fp32(value):
    if torch.is_tensor(value):return value.float() if value.is_floating_point() else value
    if isinstance(value,dict):return {k:fp32(v) for k,v in value.items()}
    if isinstance(value,(list,tuple)):return type(value)(fp32(v) for v in value)
    return value

class QueryContrastiveModule(RFDETRModelModule):
    def __init__(self,mc,tc):
        super().__init__(mc,tc)
        cfg=CONFIG['query_contrastive']
        self.query_memory=QueryMemory(cfg['classes'],cfg['queue_per_class'],self.model.class_embed.in_features,cfg['temperature'])
        self.model.dn_label_embed=torch.nn.Embedding(CONFIG['denoising']['classes'],self.model.class_embed.in_features)
        torch.nn.init.normal_(self.model.dn_label_embed.weight,std=1.)

    # 去噪钩子仅包围当前学生前向，退出后拆除；常规查询继续使用原匹配损失。
    def training_step(self,batch,batch_idx):
        samples,targets=batch
        teacher=self._resolve_eval_model()
        assert teacher is not self.model,'EMA teacher was not initialized'
        teacher.eval().requires_grad_(False)
        with torch.no_grad():teacher_outputs,teacher_features=features_forward(teacher,samples)
        strong,modes=perturb(samples)
        with DenoisingForward(self.model,targets,CONFIG['denoising']) as dn:
            outputs,features=features_forward(self.model,strong,targets)
        with torch.autocast('cuda',enabled=False):
            losses=self.criterion(fp32(outputs),targets)
            supervised=torch.stack([v*self.criterion.weight_dict[k] for k,v in losses.items() if k in self.criterion.weight_dict]).sum()
            extra,detail=consistency(outputs,teacher_outputs,targets,self.criterion.matcher,self.model_config.group_detr)
            cfg=CONFIG['query_contrastive']
            contrast,contrast_detail=query_loss(self.query_memory,outputs,teacher_outputs,features,teacher_features,
                targets,self.criterion.matcher,self.model_config.group_detr,cfg['teacher_iou_gate'])
            denoising,dn_detail=dn.loss(self.criterion,features)
        ramp=min(1.,self.current_epoch+(batch_idx+1)/self.trainer.num_training_batches)
        weight=cfg['weight'] if cfg['enabled'] else 0.
        loss=supervised+ramp*(extra+weight*contrast+CONFIG['denoising']['weight']*denoising)
        assert torch.isfinite(loss)
        self.log('train/loss',loss.detach(),on_step=False,on_epoch=True,batch_size=len(targets),sync_dist=True)
        if batch_idx%10==0:
            save(RUN/('ddp_admission' if os.getenv('STEEL_RF_ADMISSION')=='1' else 'training')/f'contrast_rank{self.global_rank}.json',
                 dict(epoch=self.current_epoch+1,batch=batch_idx+1,global_step=self.global_step,supervised=float(supervised.detach()),
                      consistency=float(extra.detach()),contrast=float(contrast.detach()),contrast_weight=weight,
                      ramp=ramp,modes=modes,denoising=float(denoising.detach()),**detail,**contrast_detail,**dn_detail))
        return loss

# 只允许新建的 dn_label_embed.weight 缺失；其他检测器参数必须完整载入。
def build_module(mc,tc,out):
    assert sha(WEIGHT)==CONFIG['initialization']['sha256']
    module=QueryContrastiveModule(mc,tc)
    checkpoint=torch.load(WEIGHT,map_location='cpu',weights_only=False)
    result=module.model.load_state_dict(checkpoint['model'],strict=False)
    assert result.missing_keys==['dn_label_embed.weight'] and not result.unexpected_keys
    save(out/('load.rank'+os.getenv('LOCAL_RANK','0')+'.json'),dict(status='passed',detector_state_exact=True,
         new_training_only_parameters=result.missing_keys,source_sha256=sha(WEIGHT),epoch=checkpoint.get('epoch')))
    return module
