"""Original RF detection criterion plus GT-aligned photometric consistency."""
# 模块说明：光度一致性训练模块：EMA 教师使用原视图，学生使用几何不变的扰动视图。
import os
import torch
from rfdetr.training import RFDETRModelModule
from support import RUN,CONFIG,save,sha,WEIGHT
from robust import perturb,consistency

def fp32(value):
    if torch.is_tensor(value):return value.float() if value.is_floating_point() else value
    if isinstance(value,dict):return {k:fp32(v) for k,v in value.items()}
    if isinstance(value,(list,tuple)):return type(value)(fp32(v) for v in value)
    return value

class RobustModule(RFDETRModelModule):
    # 监督损失保持原检测准则；附加一致性损失在首轮逐步增加，EMA 教师不参与梯度反传。
    def training_step(self,batch,batch_idx):
        samples,targets=batch
        teacher=self._resolve_eval_model()
        assert teacher is not self.model,'EMA teacher was not initialized'
        teacher.eval().requires_grad_(False)
        with torch.no_grad():teacher_outputs=teacher(samples)
        strong,modes=perturb(samples)
        outputs=self.model(strong,targets)
        with torch.autocast('cuda',enabled=False):
            losses=self.criterion(fp32(outputs),targets)
            supervised=torch.stack([v*self.criterion.weight_dict[k] for k,v in losses.items() if k in self.criterion.weight_dict]).sum()
            extra,detail=consistency(outputs,teacher_outputs,targets,self.criterion.matcher,self.model_config.group_detr)
        ramp=min(1.,self.current_epoch+(batch_idx+1)/self.trainer.num_training_batches)
        loss=supervised+ramp*extra
        assert torch.isfinite(loss)
        self.log('train/loss',loss.detach(),on_step=False,on_epoch=True,batch_size=len(targets),sync_dist=True)
        if batch_idx%25==0:
            save(RUN/('ddp_admission' if os.getenv('STEEL_RF_ADMISSION')=='1' else 'training')/f'robust_rank{self.global_rank}.json',
                 dict(epoch=self.current_epoch+1,batch=batch_idx+1,global_step=self.global_step,supervised=float(supervised.detach()),
                      consistency=float(extra.detach()),ramp=ramp,modes=modes,**detail))
        return loss

# 要求初始化检测器的全部参数严格对应，不允许静默漏载。
def build_module(mc,tc,out):
    assert sha(WEIGHT)==CONFIG['initialization']['sha256']
    module=RobustModule(mc,tc)
    checkpoint=torch.load(WEIGHT,map_location='cpu',weights_only=False)
    result=module.model.load_state_dict(checkpoint['model'],strict=True)
    assert not result.missing_keys and not result.unexpected_keys
    save(out/('load.rank'+os.getenv('LOCAL_RANK','0')+'.json'),dict(status='passed',all_model_state_exact=True,source_sha256=sha(WEIGHT),epoch=checkpoint.get('epoch')))
    return module
