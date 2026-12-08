"""Read back each formal arm's complete training state before evaluation."""
# 模块说明：核对正式训练结束的完整状态，以及移除训练专用嵌入后的推理权重。
import torch
from support import RUN,CONFIG,configs,read,save,sha
from module import QueryContrastiveModule
from checkpoint_check import same
from rfdetr.training.module_model import _namespace_from_configs,get_param_dict


def main():
    torch.set_num_threads(4)
    path=__import__('pathlib').Path(__import__('os').environ.get('STEEL_CHECKPOINT_DIRECTORY',str(RUN/'checkpoints')))/'last.ckpt';state=torch.load(path,map_location='cpu',weights_only=False)
    history=read(RUN/'training/history.json')
    assert state['epoch']+1==len(history) and state['global_step']==sum(r['optimizer_updates'] for r in history) and 1<=len(history)<=CONFIG['train']['epochs']
    mc,tc=configs();model=QueryContrastiveModule(mc,tc)
    model.load_state_dict(state['state_dict'],strict=True);same(model.state_dict(),state['state_dict'])
    opt=torch.optim.AdamW(get_param_dict(_namespace_from_configs(mc,tc),model.model),lr=tc.lr,weight_decay=tc.weight_decay,fused=False)
    opt.load_state_dict(state['optimizer_states'][0]);same(opt.state_dict(),state['optimizer_states'][0])
    scheduler=torch.optim.lr_scheduler.CosineAnnealingLR(opt,**tc.lr_scheduler_kwargs)
    scheduler.load_state_dict(state['lr_schedulers'][0]);same(scheduler.state_dict(),state['lr_schedulers'][0])
    ema=[v for v in state['callbacks'].values() if 'average_model_state_dict' in v]
    assert len(ema)==1 and ema[0]['latest_update_step']==state['global_step']
    weights=torch.load(RUN/'training/epoch_weights'/f'epoch{len(history):03d}.pth',map_location='cpu',weights_only=False)['model']
    saved={k.removeprefix('module.model.'):v for k,v in ema[0]['average_model_state_dict'].items() if k.startswith('module.model.')}
    same({k:v for k,v in weights.items() if isinstance(v,torch.Tensor)},{k:v for k,v in saved.items() if not k.startswith("dn_label_embed.")})
    assert all(0<=int(c)<=CONFIG['query_contrastive']['queue_per_class'] for c in model.query_memory.counts)
    save(RUN/'final_checkpoint_acceptance.json',dict(status='passed',epoch=len(history),global_step=state["global_step"],
        checkpoint_sha256=sha(path),model_optimizer_scheduler_ema_queue_roundtrip=True,
        complete_validation_epochs=len(history),final_ema_matches=True,queue_counts=model.query_memory.counts.tolist()))


if __name__=='__main__':main()
