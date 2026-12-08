import time
import torch
from support import RUN, read, save, sha

def verify_training():
    
    torch.set_num_threads(4)
    out=RUN/'training'
    history=read(out/'history.json')
    assert history and all(r['effective_batch']==48 and r['gt']==1279 and len(r['per_class'])==9 for r in history)
    checkpoint=torch.load(RUN/'checkpoints/last.ckpt',map_location='cpu',weights_only=False,mmap=True)
    assert checkpoint['epoch']+1==len(history) and checkpoint['global_step']==history[-1]['global_step']
    assert len(checkpoint['optimizer_states'])==len(checkpoint['lr_schedulers'])==1
    assert checkpoint['optimizer_states'][0]['state']
    assert all(torch.isfinite(t).all() for t in checkpoint['state_dict'].values() if isinstance(t,torch.Tensor))
    ema=[v for v in checkpoint['callbacks'].values() if 'average_model_state_dict' in v]
    assert len(ema)==1 and ema[0]['latest_update_step']==checkpoint['global_step']
    assert any(v.get('history')==history for v in checkpoint['callbacks'].values() if isinstance(v,dict))
    models={};entries={}
    for kind,name in [('score','best_ema'),('ap','best_ap')]:
        p=out/(name+'.pth');v=torch.load(p,map_location='cpu',weights_only=False,mmap=True)
        expected=max(history,key=(lambda r:(r['score'],r['ap50'],r['recall'],r['precision'],-r['epoch'])) if kind=='score' else (lambda r:(r['ap50'],r['score'],r['recall'],r['precision'],-r['epoch'])))
        assert v['selection']==expected and v['epoch']==expected['epoch']
        models[kind]=v['model'];entries[kind]=dict(path=str(p),sha256=sha(p),epoch=v['epoch'],selection=expected)
    same=models['score'].keys()==models['ap'].keys() and all(torch.equal(models['score'][k],models['ap'][k]) if isinstance(models['score'][k],torch.Tensor) else models['score'][k]==models['ap'][k] for k in models['score'])
    result=dict(status='passed',at=time.time(),epochs=len(history),
        global_step=checkpoint['global_step'],checkpoint_sha256=sha(RUN/'checkpoints/last.ckpt'),
        candidates=entries,models_tensor_identical=same,full_selection_pending=True)
    save(RUN/'training_readback.json',result)
    return result
