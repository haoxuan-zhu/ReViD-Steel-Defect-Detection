"""Round-trip the actual two-rank admission checkpoint and selected EMA tensors."""
# 模块说明：读取当前阶段短检查的完整断点并验证状态；短检查不代表完整训练质量。
import torch
from support import RUN,configs,save,sha
from rfdetr.training import RFDETRModelModule
from rfdetr.training.module_model import _namespace_from_configs,get_param_dict


# 递归比较张量值与嵌套状态结构，不以文件大小或文件名代替恢复检查。
def same(a,b):
    if isinstance(a,torch.Tensor):
        assert isinstance(b,torch.Tensor) and torch.equal(a.cpu(),b.cpu())
    elif isinstance(a,dict):
        assert a.keys()==b.keys()
        for k in a:same(a[k],b[k])
    elif isinstance(a,(list,tuple)):
        assert len(a)==len(b)
        for x,y in zip(a,b):same(x,y)
    else:assert a==b,(a,b)


def main():
    torch.set_num_threads(4)
    path=__import__('pathlib').Path(__import__('os').environ.get('STEEL_CHECKPOINT_DIRECTORY',str(RUN/'ddp_admission')))/'last.ckpt'
    payload=torch.load(path,map_location='cpu',weights_only=False)
    assert payload['epoch']==0 and payload['global_step']==2
    from module import QueryContrastiveModule
    mc,tc=configs();model=QueryContrastiveModule(mc,tc)
    model.load_state_dict(payload['state_dict'],strict=True)
    same(model.state_dict(),payload['state_dict'])
    optimizer=torch.optim.AdamW(get_param_dict(_namespace_from_configs(mc,tc),model.model),lr=tc.lr,
                               weight_decay=tc.weight_decay,fused=False)
    optimizer.load_state_dict(payload['optimizer_states'][0]);same(optimizer.state_dict(),payload['optimizer_states'][0])
    scheduler=torch.optim.lr_scheduler.CosineAnnealingLR(optimizer,**tc.lr_scheduler_kwargs)
    scheduler.load_state_dict(payload['lr_schedulers'][0]);same(scheduler.state_dict(),payload['lr_schedulers'][0])
    ema=[v for v in payload['callbacks'].values() if 'average_model_state_dict' in v]
    assert len(ema)==1 and ema[0]['latest_update_step']==2
    best=torch.load(RUN/'ddp_admission/best_ema.pth',map_location='cpu',weights_only=False)['model']
    saved={k.removeprefix('module.model.'):v for k,v in ema[0]['average_model_state_dict'].items() if k.startswith('module.model.')}
    same({k:v for k,v in best.items() if isinstance(v,torch.Tensor)},{k:v for k,v in saved.items() if not k.startswith("dn_label_embed.")})
    assert any(v.get('history') and len(v['history'])==1 for v in payload['callbacks'].values())
    save(RUN/'checkpoint_admission.json',dict(status='passed',checkpoint_sha256=sha(path),epoch=0,global_step=2,
         model_roundtrip_exact=True,optimizer_roundtrip_exact=True,scheduler_roundtrip_exact=True,
         ema_matches_selected_weights=True,selection_history_present=True,
         boundary='serialized training state; no claim of identical prefetched worker RNG after interruption'))
    print('checkpoint round-trip passed',flush=True)


if __name__=='__main__':main()
