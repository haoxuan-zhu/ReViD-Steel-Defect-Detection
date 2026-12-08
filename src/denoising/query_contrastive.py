"""GT-supervised decoder feature separation; no unlabelled background negatives."""
# 模块说明：以 GT 匹配的学生查询作锚点，以通过类别和 IoU 门限的教师特征维护分类别队列。
import math
import torch
import torch.distributed as dist
import torch.nn.functional as F
from rfdetr.utilities import box_ops


# 捕获最后一层解码器送入分类头的特征；无论前向是否成功均移除临时钩子。
def features_forward(model, samples, targets=None):
    captured = []
    hook = model.class_embed.register_forward_pre_hook(lambda _module, args: captured.append(args[0]))
    try:
        outputs = model(samples) if targets is None else model(samples, targets)
    finally:
        hook.remove()
    assert len(captured) == 1 and captured[0].ndim == 4
    features = captured[0][-1]
    assert features.shape[:2] == outputs['pred_logits'].shape[:2]
    return outputs, features


class QueryMemory(torch.nn.Module):
    def __init__(self, classes, capacity, dimensions, temperature):
        super().__init__()
        self.register_buffer('bank', torch.zeros(classes, capacity, dimensions))
        self.register_buffer('counts', torch.zeros(classes, dtype=torch.long))
        self.register_buffer('cursor', torch.zeros(classes, dtype=torch.long))
        self.temperature = temperature

    # 入队前分离梯度并归一化；分布式时按真实长度汇总，排除补齐项。
    @torch.no_grad()
    def insert(self, features, labels):
        features = features.detach().to(device=self.bank.device, dtype=torch.float32)
        labels = labels.detach().to(device=self.bank.device, dtype=torch.long)
        if dist.is_initialized() and dist.get_world_size() > 1:
            lengths = [torch.zeros(1, device=features.device, dtype=torch.long) for _ in range(dist.get_world_size())]
            dist.all_gather(lengths, torch.tensor([len(labels)], device=features.device))
            lengths = [int(x.item()) for x in lengths]
            maximum = max(lengths)
            if maximum == 0:
                return
            padded = features.new_zeros(maximum, features.shape[-1])
            padded_labels = labels.new_full((maximum,), -1)
            padded[:len(labels)] = features
            padded_labels[:len(labels)] = labels
            gathered = [torch.empty_like(padded) for _ in lengths]
            gathered_labels = [torch.empty_like(padded_labels) for _ in lengths]
            dist.all_gather(gathered, padded)
            dist.all_gather(gathered_labels, padded_labels)
            features = torch.cat([x[:n] for x, n in zip(gathered, lengths)])
            labels = torch.cat([x[:n] for x, n in zip(gathered_labels, lengths)])
        assert torch.isfinite(features).all()
        assert ((labels >= 0) & (labels < len(self.counts))).all()
        features = F.normalize(features, dim=-1)
        for feature, label in zip(features, labels.tolist()):
            index = int(self.cursor[label])
            self.bank[label, index].copy_(feature)
            self.cursor[label] = (index + 1) % self.bank.shape[1]
            self.counts[label] = min(int(self.counts[label]) + 1, self.bank.shape[1])

    # 分类别计算 log-mean-exp 相似度再做交叉熵；少于两类或没有有效锚点时返回可反传零值。
    def loss(self, features, labels):
        zero = features.sum() * 0
        active = (self.counts > 0).nonzero(as_tuple=False).flatten()
        if len(active) < 2 or len(labels) == 0:
            return zero
        mapping = labels.new_full((len(self.counts),), -1)
        mapping[active] = torch.arange(len(active), device=labels.device)
        keep = mapping[labels] >= 0
        if not keep.any():
            return zero
        anchors = F.normalize(features[keep].float(), dim=-1)
        logits = []
        for cid in active.tolist():
            # Clone prevents subsequent FIFO writes from invalidating backward.
            keys = self.bank[cid, :int(self.counts[cid])].detach().clone().float()
            logits.append(torch.logsumexp(anchors @ keys.T / self.temperature, dim=-1) - math.log(len(keys)))
        return F.cross_entropy(torch.stack(logits, dim=-1), mapping[labels[keep]])


# 只将正确类别且满足 IoU 门限的教师 GT 匹配特征入队，不把未标注背景作为对比负类。
def query_loss(memory, student, teacher, student_features, teacher_features, targets, matcher, groups, gate):
    device = student_features.device
    with torch.no_grad():
        s = {k:student[k].detach().float() for k in ('pred_logits', 'pred_boxes')}
        t = {k:teacher[k].detach().float() for k in ('pred_logits', 'pred_boxes')}
        si = matcher(s, targets, group_detr=groups)
        ti = matcher(t, targets, group_detr=1)
    anchors, labels, keys, key_labels = [], [], [], []
    for batch, ((sq, sg), (tq, tg)) in enumerate(zip(si, ti)):
        sq, sg, tq, tg = [v.to(device) for v in (sq, sg, tq, tg)]
        if len(sq):
            anchors.append(student_features[batch, sq])
            labels.append(targets[batch]['labels'][sg])
        if len(tq):
            boxes = t['pred_boxes'][batch, tq]
            gt = targets[batch]['boxes'][tg]
            iou, _ = box_ops.elementwise_box_iou(box_ops.box_cxcywh_to_xyxy(boxes), box_ops.box_cxcywh_to_xyxy(gt))
            truth = targets[batch]['labels'][tg]
            keep = (iou >= gate) & (t['pred_logits'][batch, tq].argmax(-1) == truth)
            keys.append(teacher_features[batch, tq[keep]])
            key_labels.append(truth[keep])
    empty_labels = torch.empty(0, device=device, dtype=torch.long)
    key_tensor = torch.cat(keys) if keys else teacher_features.reshape(-1, teacher_features.shape[-1])[:0]
    memory.insert(key_tensor, torch.cat(key_labels) if key_labels else empty_labels)
    anchor_tensor = torch.cat(anchors) if anchors else student_features.reshape(-1, student_features.shape[-1])[:0]
    loss = memory.loss(anchor_tensor, torch.cat(labels) if labels else empty_labels)
    return loss, dict(anchors=len(anchor_tensor), accepted_teacher=len(key_tensor),
                      queue_counts=memory.counts.tolist(), classes_active=int((memory.counts > 0).sum()))
