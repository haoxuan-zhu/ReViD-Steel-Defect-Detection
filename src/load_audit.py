"""Require complete learned-state loading; admit only disabled empty keypoint buffer."""
# 模块说明：审计公开初始化的模型加载；仅允许明确禁用且为空的关键点缓冲缺项。
import os
import torch
from support import save
from rfdetr.training import RFDETRModelModule
def build_module(mc,tc,out):
    original=torch.nn.Module.load_state_dict;audits=[]
    def audited(module,state,*a,**kw):
        result=original(module,state,*a,**kw)
        if 'class_embed.weight' in state and any(k.startswith('backbone.') for k in state):
            missing=list(result.missing_keys);allowed=[]
            if '_kp_active_mask' in missing:
                assert '_kp_active_mask' not in dict(module.named_parameters())
                assert module.get_buffer('_kp_active_mask').numel()==0 and not mc.use_grouppose_keypoints
                allowed=['_kp_active_mask']
            audit=dict(missing=missing,allowed_empty_buffers=allowed,missing_network_state=[k for k in missing if k not in allowed],unexpected=list(result.unexpected_keys))
            assert not audit['missing_network_state'] and not audit['unexpected'],audit
            audits.append(audit)
        return result
    torch.nn.Module.load_state_dict=audited
    try:module=RFDETRModelModule(mc,tc)
    finally:torch.nn.Module.load_state_dict=original
    assert audits
    save(out/('load.rank'+os.environ.get('LOCAL_RANK','0')+'.json'),dict(status='passed',audits=audits))
    return module
