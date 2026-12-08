"""Resource-admitted RF-DETR with source-disjoint, per-epoch competition validation."""
# 模块说明：正样本去噪阶段控制器：保存可恢复训练状态，导出时移除仅训练使用的去噪嵌入。
import argparse
import math
import os
import time
import traceback
from pathlib import Path
from support import ROOT,RUN,SPLIT,DATA,CONFIG,CONFIG_PATH,CLASSES,configs,read,save,sha,ground_truths,model_contract,prepare_data
import torch
import torch.distributed as dist
from pytorch_lightning import Callback, seed_everything
from pytorch_lightning.callbacks import ModelCheckpoint
from rfdetr.training import RFDETRModelModule, build_trainer
from rfdetr.training.callbacks.ema import RFDETREMACallback
from ema import QueryEMA
from group_dn import inference_state
from data import SteelData
from native_metrics import source_prediction,metrics,ROUND2_CLASSES
from round2_score import scan,verify_point


class SteelScore(Callback):
    def __init__(self,out,admission=False):
        self.out=Path(out);self.admission=admission;self.history=[];self.best=None;self.rows={};self.started=time.time()
        self.names=[r['source'] for r in read(SPLIT/'validation_inputs.json')]
        self.gts,self.sizes=ground_truths(DATA,self.names)
        self.gts=[g for g in self.gts if g.category in ROUND2_CLASSES]
        assert len(self.names)==640 and len(self.gts)==1270

    def state_dict(self):
        return dict(history=self.history,best=self.best,rng_by_rank=getattr(self,'rng_by_rank',None))

    def load_state_dict(self,state_dict):
        self.history=state_dict['history'];self.best=state_dict['best']
        self.rng_by_rank=state_dict.get('rng_by_rank')

    def on_fit_start(self,trainer,module):
        for group in trainer.optimizers[0].param_groups:
            group.setdefault('_steel_initial_lr',group['lr'])

    # 恢复时在 Lightning 完成状态载入后，比较模型、优化器、调度器、EMA 及选择历史。
    def on_train_start(self,trainer,module):
        # Optimizer restoration occurs after on_fit_start in Lightning.
        if trainer.is_global_zero and trainer.ckpt_path:
            from checkpoint_check import same
            saved=torch.load(trainer.ckpt_path,map_location='cpu',weights_only=False)
            same(module.state_dict(),saved['state_dict'])
            same(trainer.optimizers[0].state_dict(),saved['optimizer_states'][0])
            same(trainer.lr_scheduler_configs[0].scheduler.state_dict(),saved['lr_schedulers'][0])
            same(self.state_dict(),saved['callbacks'][self.state_key])
            ema=next(c for c in trainer.callbacks if isinstance(c,RFDETREMACallback))
            same(ema.state_dict(),saved['callbacks'][ema.state_key])
            save(self.out/'resume_verification.json',dict(status='passed',at=time.time(),
                epoch=saved['epoch']+1,global_step=saved['global_step'],checkpoint_sha256=sha(trainer.ckpt_path),
                model_optimizer_scheduler_ema_selection_exact=True,config_sha256=sha(CONFIG_PATH),
                batch_size=CONFIG['train']['batch_size'],effective_batch=CONFIG['train']['batch_size']*trainer.world_size*CONFIG['train']['grad_accum_steps'],
                boundary='epoch boundary; worker prefetch RNG is not claimed bitwise identical'))
            del saved
        trainer.strategy.barrier()
        if trainer.ckpt_path and self.rng_by_rank:
            import random,numpy as np
            rng=self.rng_by_rank[trainer.global_rank]
            random.setstate(rng['python'])
            ns=rng['numpy'];np.random.set_state((ns[0],np.array(ns[1],dtype=np.uint32),ns[2],ns[3],ns[4]))
            torch.set_rng_state(torch.tensor(rng['torch'],dtype=torch.uint8))
            torch.cuda.set_rng_state(torch.tensor(rng['cuda'],dtype=torch.uint8))

    def on_train_epoch_start(self,trainer,module):
        import shutil
        if shutil.disk_usage(self.out).free < 3200*1024**2:
            raise RuntimeError('Storage safety floor reached; preserve previous complete checkpoint')
        if trainer.is_global_zero:
            groups=trainer.optimizers[0].param_groups
            save(self.out/'learning_rates.json',dict(epoch=trainer.current_epoch+1,at=time.time(),
                 groups=[dict(lr=g['lr'],initial_lr=g['_steel_initial_lr']) for g in groups],
                 scheduler=trainer.lr_scheduler_configs[0].scheduler.state_dict()))
            save(self.out/'state.json',dict(stage='training',epoch=trainer.current_epoch+1,
                 global_step=trainer.global_step,pid=os.getpid(),at=time.time(),best=self.best,admission=self.admission))
            if not self.admission:
                save(self.out/'checkpoint_status.json',dict(epoch=trainer.current_epoch+1,local_storage=True))
        trainer.strategy.barrier()
        self.epoch_started=time.time();self.train_seconds=None
        self.optimizer_step_at_epoch_start=trainer.global_step
        torch.cuda.reset_peak_memory_stats()

    def on_train_batch_start(self,trainer,module,batch,batch_idx):
        if batch_idx==0:self.first_batch_at=time.time()
        if self.admission:
            samples,targets=batch
            coverage=getattr(self,'coverage',dict(positive=0,empty=0,max_targets=0,max_side=0,batches=0))
            for target in targets:
                n=len(target['labels']);coverage['positive']+=int(n>0);coverage['empty']+=int(n==0)
                coverage['max_targets']=max(coverage['max_targets'],n)
            coverage['max_side']=max(coverage['max_side'],*samples.tensors.shape[-2:]);coverage['batches']+=1
            self.coverage=coverage
            save(self.out/f'coverage.rank{trainer.global_rank}.json',coverage)

    def on_before_backward(self,trainer,module,loss):
        if not torch.isfinite(loss): raise FloatingPointError('Nonfinite training loss')

    def on_before_optimizer_step(self,trainer,module,optimizer):
        finite=torch.stack([torch.isfinite(p.grad).all() for p in module.parameters() if p.grad is not None]).all()
        if not finite: raise FloatingPointError('Nonfinite gradient; BF16 has no skipped-step scaler')

    def on_train_batch_end(self,trainer,module,outputs,batch,batch_idx):
        if trainer.is_global_zero and batch_idx%25==0:
            save(self.out/'state.json',dict(stage='training',epoch=trainer.current_epoch+1,batch=batch_idx+1,
                 batches=trainer.num_training_batches,global_step=trainer.global_step,pid=os.getpid(),at=time.time(),
                 elapsed_seconds=time.time()-self.started,admission=self.admission))

    def on_validation_epoch_start(self,trainer,module):
        self.rows={}
        if trainer.is_global_zero and not trainer.sanity_checking:
            self.train_seconds=time.time()-self.epoch_started;self.validation_started=time.time()
            save(self.out/'state.json',dict(stage='validating',epoch=trainer.current_epoch+1,pid=os.getpid(),at=time.time()))

    def on_validation_batch_end(self,trainer,module,outputs,batch,batch_idx,dataloader_idx=0):
        for target,result in zip(outputs['targets'],outputs['results']):
            name=self.names[int(target['image_id'].item())-1];w,h=self.sizes[name]
            boxes=result['boxes'].detach().float().cpu();scores=result['scores'].detach().float().cpu()
            labels=result['labels'].detach().cpu()
            assert torch.isfinite(boxes).all() and torch.isfinite(scores).all()
            rows=[]
            for box,score,cid in zip(boxes.tolist(),scores.tolist(),labels.tolist()):
                # RF-DETR builds num_classes+1 logits; slot 9 has no dataset category.
                assert 0<=cid<=9 and 0<=score<=1,(cid,score)
                if cid in (8,9) or score<CONFIG['selection']['prediction_floor']:continue
                x,y,x2,y2=box;x=max(0,min(w,x));x2=max(0,min(w,x2));y=max(0,min(h,y));y2=max(0,min(h,y2))
                if x2<=x or y2<=y:continue
                rows.append(dict(image_id=name,category_id=cid+1,bbox=[x,y,x2-x,y2-y],score=score))
            assert name not in self.rows
            self.rows[name]=rows

    # 先汇总全部验证分片并核对覆盖，再选阈值和保存结果；验证失败不能跳过继续训练。
    def on_validation_epoch_end(self,trainer,module):
        if trainer.sanity_checking:return
        gathered=[None]*trainer.world_size
        if trainer.world_size>1:dist.all_gather_object(gathered,self.rows)
        else:gathered[0]=self.rows
        packet=[None]
        if trainer.is_global_zero:
            merged={}
            for rank_rows in gathered:
                for name,rows in rank_rows.items():
                    assert name not in merged,'Duplicated validation source across ranks'
                    merged[name]=rows
            if self.admission:
                assert len(merged)==2*trainer.world_size
                result=dict(score=0.,ap50=0.,recall=0.,precision=0.,threshold=1.,quality_claim=False)
            else:
                assert set(merged)==set(self.names)
                rows=[r for name in self.names for r in merged[name]]
                predictions=[source_prediction(r,set(self.names)) for r in rows]
                point,_,_=scan(self.gts,predictions,self.sizes)
                verify_point(self.gts,predictions,self.sizes,point)
                result=metrics(self.gts,rows,self.sizes,point['threshold'])
                assert abs(result['score']-point['score'])<1e-9
            epoch=trainer.current_epoch+1
            result.update(epoch=epoch,global_step=trainer.global_step,elapsed_seconds=time.time()-self.started,
                train_seconds=self.train_seconds,validation_and_selection_seconds=time.time()-self.validation_started,
                batch_size=CONFIG['train']['batch_size'],effective_batch=CONFIG['train']['batch_size']*trainer.world_size*CONFIG['train']['grad_accum_steps'],
                config_sha256=sha(CONFIG_PATH),peak_allocated_bytes=torch.cuda.max_memory_allocated(),peak_reserved_bytes=torch.cuda.max_memory_reserved())
            if hasattr(self,'optimizer_step_at_epoch_start'):
                micro=int(trainer.num_training_batches);acc=CONFIG['train']['grad_accum_steps']
                result.update(microbatches_per_rank=micro,optimizer_updates=trainer.global_step-self.optimizer_step_at_epoch_start,
                    final_accumulation_microbatches=micro%acc or acc,
                    effective_batch_note='48 for full accumulation; the last accumulation may be smaller; no manual dropping')
            epoch_dir=self.out/'validation'/f'epoch{epoch:03d}'
            assert not (epoch_dir/'result.json').exists(),'Refusing to overwrite a completed epoch'
            for name,rows in merged.items():save(epoch_dir/'cache'/(name+'.json'),rows)
            save(epoch_dir/'result.json',result)
            rank=lambda r:(r['score'],r['ap50'],r['recall'],r['precision'],-r['epoch'])
            improved=self.best is None or rank(result)>rank(self.best)
            if improved:
                self.best=result
                weights={k:v.detach().cpu() if isinstance(v,torch.Tensor) else v
                         for k,v in inference_state(module._resolve_eval_model()).items()}
                target=self.out/'best_ema.pth';tmp=target.with_suffix('.tmp')
                torch.save(dict(model=weights,epoch=epoch,model_config=module.model_config.model_dump(),
                                config=CONFIG,selection=result,contract_sha256=sha(RUN/'contract.json'),
                                runtime_config_sha256=sha(CONFIG_PATH)),tmp)
                os.replace(tmp,target)
                save(self.out/'best.json',dict(metrics=result,weight_sha256=sha(target),path=str(target)))
            if not self.admission:
                epoch_weight=self.out/'epoch_weights'/f'epoch{epoch:03d}.pth'
                epoch_weight.parent.mkdir(exist_ok=True)
                weights={k:v.detach().cpu() if isinstance(v,torch.Tensor) else v
                         for k,v in inference_state(module._resolve_eval_model()).items()}
                tmp=epoch_weight.with_suffix('.tmp')
                torch.save(dict(model=weights,epoch=epoch,selection=result,config=CONFIG),tmp)
                os.replace(tmp,epoch_weight)
                save(epoch_weight.with_suffix('.json'),dict(epoch=epoch,sha256=sha(epoch_weight)))
            self.history.append(result);save(self.out/'history.json',self.history)
            if not self.admission:
                from retention import preserve
                preserve(self.out,self.history,self.best)
            packet[0]=dict(result=result,best=self.best,history=self.history)
            print('STEEL_EPOCH '+__import__('json').dumps(result),flush=True)
        if trainer.world_size>1:dist.broadcast_object_list(packet,src=0)
        self.best=packet[0]['best'];self.history=packet[0]['history']
        module.log('steel/score',packet[0]['result']['score'],sync_dist=False)
        module.log('steel/selection_epoch',float(self.best['epoch']),sync_dist=False)
        import random,numpy as np
        ns=np.random.get_state()
        rng=dict(python=random.getstate(),numpy=(ns[0],ns[1].tolist(),ns[2],ns[3],ns[4]),
                 torch=torch.get_rng_state().tolist(),cuda=torch.cuda.get_rng_state().tolist())
        self.rng_by_rank=[None]*trainer.world_size
        if trainer.world_size>1:dist.all_gather_object(self.rng_by_rank,rng)
        else:self.rng_by_rank[0]=rng
        if not trainer.optimizers:
            return  # Standalone validation has no optimizer or training schedule.
        # Plateau scheduling decouples decay from an unknown convergence epoch.
        epoch=trainer.current_epoch+1
        reduced=all(g['lr']<=max(g['_steel_initial_lr']*CONFIG['selection']['early_stop_requires_lr_reduced_to_fraction'],CONFIG['train']['lr_scheduler_kwargs']['eta_min'])
                    for g in trainer.optimizers[0].param_groups)
        if (not self.admission and epoch>=CONFIG['selection']['minimum_epochs'] and reduced
                and epoch-self.best['epoch']>=CONFIG['selection']['no_score_improvement_patience']):
            trainer.should_stop=True
        if not self.admission and time.time()-self.started >= CONFIG['budget']['max_training_wall_hours']*3600:
            trainer.should_stop=True
            if trainer.is_global_zero:save(self.out/'budget_stop.json',dict(epoch=epoch,reason='registered training wall budget; not a convergence claim',hours=CONFIG['budget']['max_training_wall_hours'],at=time.time()))

    def on_fit_end(self,trainer,module):
        if trainer.is_global_zero:
            save(self.out/'state.json',dict(stage='completed',epochs=len(self.history),best=self.best,
                 at=time.time(),admission=self.admission,power_action='keep_on',next='best complete TTA qualification'))
            if not self.admission:
                save(self.out/'checkpoint_status.json',dict(epoch=trainer.current_epoch+1,local_storage=True))


# 完整断点每轮更新，包含可恢复训练状态；最佳推理权重由验证回调独立选取。
def checkpoint_callback(out):
    # Best EMA is selected above. The resumable state must advance every epoch,
    # including epochs whose validation score does not improve.
    location = out if Path(out).name=='ddp_admission' else RUN/'checkpoints'
    location = Path(os.environ.get('STEEL_CHECKPOINT_DIRECTORY', str(location)))
    return ModelCheckpoint(dirpath=location,filename='resume-full',monitor=None,
                           save_top_k=1,save_last="link",every_n_epochs=1,
                           save_on_train_epoch_end=False)


# 短检查只验证流程与恢复，不作为模型质量结果；正式训练遵循配置中的轮数和预算。
def main():
    p=argparse.ArgumentParser();p.add_argument('--prepare',action='store_true');p.add_argument('--admission',action='store_true')
    p.add_argument('--resume');p.add_argument('--baseline',action='store_true');a=p.parse_args()
    torch.set_num_threads(4);seed_everything(CONFIG['seed'],workers=True)
    if a.prepare:
        prepare_data();save(RUN/'contract.json',model_contract());return
    assert read(RUN/'data_audit.json')['status']=='passed'
    out=RUN/('baseline' if a.baseline else 'ddp_admission' if a.admission else 'training')
    mc,tc=configs(out)
    if a.admission:
        os.environ['STEEL_RF_ADMISSION']='1'
        tc.epochs=2 if a.resume else 1;tc.num_workers=2;tc.warmup_epochs=0
    callback=SteelScore(out,a.admission)
    if a.baseline:callback.epoch_started=time.time()
    ckpt=checkpoint_callback(out)
    trainer=build_trainer(tc,mc,callbacks=[QueryEMA(decay=tc.ema_decay,tau=tc.ema_tau),callback,ckpt],
                          limit_train_batches=2*tc.grad_accum_steps if a.admission else 1.0,
                          limit_val_batches=2 if a.admission else 1.0,
                          enable_model_summary=False)
    assert mc.pretrain_weights is None
    assert sha(__import__('support').WEIGHT)==CONFIG['initialization']['sha256']
    from module import build_module
    module=build_module(mc,tc,out);data=SteelData(mc,tc)
    if a.baseline:
        trainer.validate(module,datamodule=data)
    else:
        trainer.fit(module,datamodule=data,ckpt_path=a.resume)


if __name__=='__main__':main()
