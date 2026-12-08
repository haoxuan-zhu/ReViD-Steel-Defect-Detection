"""Positive GT denoising adapted to RF-DETR's contiguous GroupDETR layout.

Mechanism reference: DN-DETR (arXiv:2203.01305). This implementation uses
RF-DETR's IoU-aware BCE and normalized reference boxes, not DINO's negative
queries or inverse-sigmoid coordinates. No unannotated region is labelled
as background by this additional objective.
"""
# 模块说明：正样本去噪适配 GroupDETR：训练时追加带扰动的 GT 查询，推理仍使用原检测结构。
import torch
from rfdetr.utilities import box_ops


# 只导出普通检测器参数，排除 dn_label_embed；推理无需 GT 或去噪查询。
def inference_state(model):
    return {k: v for k, v in model.state_dict().items() if not k.startswith('dn_label_embed.')}


# 每个连续组内按“额外 GT 查询、普通查询”排列，保持 RF-DETR 的分组张量布局。
def pack(normal, extra, groups):
    b, q, d = normal.shape
    assert q % groups == 0 and extra.shape[:2] == (b, groups)
    return torch.cat((extra, normal.reshape(b, groups, q // groups, d)), 2).reshape(b, -1, d)


# 沿查询维拆出普通与去噪分支，保持解码器层数和 batch 维度不变。
def split(tensor, groups, count):
    grouped = tensor.reshape(*tensor.shape[:-2], groups, -1, tensor.shape[-1])
    return grouped[..., count:, :].flatten(-3, -2), grouped[..., :count, :].flatten(-3, -2)


class DenoisingForward:
    def __init__(self, model, targets, cfg):
        assert model.training and model.bbox_reparam
        assert model.transformer.num_registers == 0
        assert not model.transformer.decoder.enable_keypoint_processing
        self.model, self.targets, self.cfg = model, targets, cfg
        self.groups = model.group_detr
        self.handles = []
        self.captured = None
        self.count = 0

    # 从每张图最多抽取规定数量的 GT；噪声只用于查询输入，监督目标保留原类别和坐标。
    def _before(self, decoder, args, kwargs):
        normal, memory = args
        cfg = self.cfg
        device = normal.device
        selected = [torch.randperm(len(t['labels']), device=device)[:cfg['max_targets_per_image']]
                    for t in self.targets]
        maximum = max(map(len, selected), default=0)
        if maximum == 0:
            return args, kwargs
        b, total, dim = normal.shape
        g, repeats = self.groups, cfg['repeats']
        q, count = total // g, maximum * repeats
        self.count = count
        assert total == g * 300 and len(self.targets) == b
        assert kwargs.get('tgt_mask') is None and kwargs.get('tgt_key_padding_mask') is None
        labels = torch.zeros(b, g, count, dtype=torch.long, device=device)
        boxes = torch.full((b, g, count, 4), .5, device=device)
        valid = torch.zeros(b, g, count, dtype=torch.bool, device=device)
        for bi, ids in enumerate(selected):
            n = len(ids)
            for ri in range(repeats):
                sl = slice(ri * maximum, ri * maximum + n)
                labels[bi, :, sl] = self.targets[bi]['labels'][ids]
                boxes[bi, :, sl] = self.targets[bi]['boxes'][ids].float()
                valid[bi, :, sl] = True
        self.labels, self.boxes, self.valid = labels, boxes, valid
        noisy_labels = labels.clone()
        corrupt = (torch.rand(labels.shape, device=device) < cfg['label_noise']) & valid
        offsets = torch.randint(1, cfg['classes'], labels.shape, device=device)
        noisy_labels = torch.where(corrupt, (noisy_labels + offsets) % cfg['classes'], noisy_labels)
        extra = self.model.dn_label_embed(noisy_labels).to(normal.dtype)
        extra = extra * valid[..., None]
        # Jitter corners proportionally to the GT width/height; keep valid boxes.
        corners = box_ops.box_cxcywh_to_xyxy(boxes)
        extent = torch.cat((boxes[..., 2:], boxes[..., 2:]), -1) * .5
        corners = (corners + (torch.rand_like(corners) * 2 - 1) * extent * cfg['box_noise']).clamp(0, 1)
        lo = torch.minimum(corners[..., :2], corners[..., 2:]).clamp(max=1-1e-5)
        hi = torch.maximum(corners[..., :2], corners[..., 2:]).clamp(min=1e-5)
        hi = torch.maximum(hi, lo + 1e-5)
        reference = box_ops.box_xyxy_to_cxcywh(torch.cat((lo, hi), -1))
        mask = torch.zeros(count + q, count + q, dtype=torch.bool, device=device)
        mask[count:, :count] = True
        for ri in range(repeats):
            lo_i, hi_i = ri * maximum, (ri + 1) * maximum
            mask[lo_i:hi_i, :lo_i] = True
            mask[lo_i:hi_i, hi_i:count] = True
        padding = torch.cat((~valid[:, 0], torch.zeros(b, q, dtype=torch.bool, device=device)), 1)
        # RF-DETR concatenates each group's B images along the batch dimension.
        kwargs = dict(kwargs, tgt_mask=mask, tgt_key_padding_mask=padding.repeat(g, 1),
                      refpoints_unsigmoid=pack(kwargs['refpoints_unsigmoid'], reference.to(normal.dtype), g))
        return (pack(normal, extra, g), memory), kwargs

    # 把去噪分支留给辅助损失，正常输出中移除额外查询，避免进入常规匹配。
    def _after(self, decoder, args, kwargs, output):
        if not self.count:
            return output
        assert len(output) == 2
        hs, refs = output
        regular_hs, dn_hs = split(hs, self.groups, self.count)
        regular_refs, dn_refs = split(refs, self.groups, self.count)
        assert regular_hs.shape[-2] == self.groups * 300
        self.captured = dn_hs, dn_refs
        return regular_hs, regular_refs

    def __enter__(self):
        decoder = self.model.transformer.decoder
        self.handles = [decoder.register_forward_pre_hook(self._before, with_kwargs=True),
                        decoder.register_forward_hook(self._after, with_kwargs=True)]
        return self

    def __exit__(self, *_):
        for handle in self.handles:
            handle.remove()
        self.handles = []

    # 去除 padding 后对已知 GT 对应关系计算各解码层损失；不额外匹配为背景。
    def loss(self, criterion, fallback):
        if self.captured is None:
            return fallback.sum() * 0, dict(dn_targets=0, dn_queries_per_group=0)
        assert criterion.ia_bce_loss
        hs, refs = self.captured
        # This runs after removal of feature-capture hooks and GT decoder hooks.
        logits = self.model.class_embed(hs.float()).float()
        delta = self.model.bbox_embed(hs.float()).float()
        refs = refs.float()
        boxes = torch.cat((delta[..., :2] * refs[..., 2:] + refs[..., :2],
                           delta[..., 2:].exp() * refs[..., 2:]), -1)
        keep = self.valid.flatten(1, 2)
        labels = self.labels.flatten(1, 2)[keep]
        truth = self.boxes.flatten(1, 2)[keep]
        n = len(labels)
        assert n > 0
        targets = [dict(labels=labels, boxes=truth)]
        index = torch.arange(n, device=labels.device)
        indices = [(index, index)]
        denominator = logits.new_tensor(float(n))
        total = logits.sum() * 0
        detail = {}
        for layer in range(len(logits)):
            # Remove padded queries altogether before the loss, including BCE.
            outputs = dict(pred_logits=logits[layer][keep].unsqueeze(0),
                           pred_boxes=boxes[layer][keep].unsqueeze(0))
            losses = criterion.loss_labels(outputs, targets, indices, denominator, log=False)
            losses.update(criterion.loss_boxes(outputs, targets, indices, denominator))
            total = total + sum(v * criterion.weight_dict[k] for k, v in losses.items()
                                if k in criterion.weight_dict)
            detail[f'dn_layer{layer}'] = {k: float(v.detach()) for k, v in losses.items()}
        assert torch.isfinite(total)
        return total, dict(dn_targets=n, dn_queries_per_group=self.count, **detail)
