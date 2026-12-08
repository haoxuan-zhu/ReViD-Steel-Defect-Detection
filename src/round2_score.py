"""Round-two eight-class score, with AP recomputed for each retained prefix.

This is a local proxy: existing micro IoU=.5 matching plus COCO AP50/100.
Global score ties are kept together, as they are in actual threshold exports.
"""
# 模块说明：逐轮验证使用的全局阈值事件搜索；阈值改变后同步计算 P/R 和 AP，保持评价口径一致。
from collections import defaultdict
from contextlib import redirect_stdout
import io
import numpy as np

from build_yolo_dataset import CLASSES
from evaluate_detections import match_class

ROUND2_CLASSES = tuple(c for c in CLASSES if c != 'qilie')


def coco_evaluate(gts, predictions, sizes, classes):
    from pycocotools.coco import COCO
    from pycocotools.cocoeval import COCOeval
    ids = {name: i + 1 for i, name in enumerate(sizes)}
    cats = {c: i + 1 for i, c in enumerate(classes)}
    annotations, rows = [], []
    for g in gts:
        if g.category not in cats:
            continue
        x, y, x2, y2 = g.bbox
        annotations.append(dict(id=len(annotations)+1, image_id=ids[g.image_id],
            category_id=cats[g.category], bbox=[x,y,x2-x,y2-y],
            area=(x2-x)*(y2-y), iscrowd=0))
    for p in predictions:
        if p.category not in cats:
            continue
        x,y,x2,y2 = p.bbox
        rows.append(dict(image_id=ids[p.image_id], category_id=cats[p.category],
                         bbox=[x,y,x2-x,y2-y], score=p.score))
    with redirect_stdout(io.StringIO()):
        coco = COCO()
        coco.dataset = dict(info={}, images=[dict(id=ids[n], width=wh[0], height=wh[1])
            for n,wh in sizes.items()], categories=[dict(id=i,name=c) for c,i in cats.items()],
            annotations=annotations)
        coco.createIndex()
        if rows:
            detections = coco.loadRes(rows)
        else:
            detections = COCO()
            detections.dataset = dict(coco.dataset, annotations=[])
            detections.createIndex()
        ev = COCOeval(coco, detections, 'bbox')
        ev.params.iouThrs = np.array([.5])
        ev.params.areaRng = [[0, 1e10]]
        ev.params.areaRngLbl = ['all']
        ev.params.maxDets = [100]
        ev.evaluate()
        ev.accumulate()
    precision = ev.eval['precision']
    valid = precision[precision >= 0]
    return ev, float(valid.mean()) if valid.size else 0.


# 按相同分数组合阈值事件；每个保留前缀对应自身 AP，不混用过滤前 AP。
def scan(gts, predictions, sizes, classes=ROUND2_CLASSES):
    """Exact score sweep for the declared proxy; no per-class threshold fitting."""
    gts = [g for g in gts if g.category in classes]
    predictions = [p for p in predictions if p.category in classes]
    if not gts or not predictions:
        raise ValueError('Expected nonempty ground truth and predictions')
    pr_events = defaultdict(lambda: [0, 0])
    for c in classes:
        matches,_ = match_class([g for g in gts if g.category == c],
                                [p for p in predictions if p.category == c], .5)
        for m in matches:
            pr_events[m.prediction.score][0] += int(m.is_true_positive)
            pr_events[m.prediction.score][1] += 1
    ev, full_ap = coco_evaluate(gts, predictions, sizes, classes)
    ap_events = defaultdict(float)
    positive_classes = 0
    for cid in ev.params.catIds:
        parts = [e for e in ev.evalImgs if e is not None and e['category_id'] == cid]
        n_gt = sum(int(np.count_nonzero(~e['gtIgnore'].astype(bool))) for e in parts)
        if not n_gt:
            continue
        positive_classes += 1
        if not parts:
            continue
        scores = np.concatenate([np.array(e['dtScores']) for e in parts])
        order = np.argsort(-scores, kind='mergesort')
        true = np.concatenate([(e['dtMatches'][0] > 0) & ~e['dtIgnore'][0] for e in parts])[order]
        false = np.concatenate([(e['dtMatches'][0] == 0) & ~e['dtIgnore'][0] for e in parts])[order]
        tps, fps = np.cumsum(true), np.cumsum(false)
        recalls = tps / n_gt
        precisions = tps / (tps + fps + np.spacing(1))
        envelope = np.zeros(len(ev.params.recThrs), dtype=float)
        for score, recall, precision in zip(scores[order], recalls, precisions):
            stop = np.searchsorted(ev.params.recThrs, recall, side='right')
            before = float(envelope[:stop].sum())
            np.maximum(envelope[:stop], precision, out=envelope[:stop])
            ap_events[float(score)] += (float(envelope[:stop].sum()) - before) / len(envelope)
    if not positive_classes:
        raise ValueError('No positive classes')
    curve, tp, count, ap = [], 0, 0, 0.
    for threshold in sorted(set(pr_events) | set(ap_events), reverse=True):
        tp += pr_events[threshold][0]
        count += pr_events[threshold][1]
        ap += ap_events[threshold] / positive_classes
        precision, recall = tp/count, tp/len(gts)
        total = 100 * (.2*precision + .6*recall + .2*ap)
        curve.append(dict(threshold=threshold, tp=tp, fp=count-tp,
            precision=precision, recall=recall, ap50=ap, score=total,
            passes_total60=total > 60))
    if abs(curve[-1]['ap50'] - full_ap) > 1e-11:
        raise AssertionError(('Full AP mismatch', curve[-1]['ap50'], full_ap))
    best = max(curve, key=lambda d:(d['score'], d['recall'], d['precision'], d['threshold']))
    return best, curve, full_ap


def at_threshold(curve, threshold):
    kept = [p for p in curve if p['threshold'] >= threshold]
    if not kept:
        return dict(threshold=threshold,tp=0,fp=0,precision=0.,recall=0.,ap50=0.,score=0.,passes_total60=False)
    return dict(kept[-1],threshold=threshold)


# 重新过滤预测并独立调用匹配和 COCO 评价，以重放核对所选工作点。
def verify_point(gts, predictions, sizes, point, classes=ROUND2_CLASSES):
    filtered = [p for p in predictions if p.category in classes and p.score >= point['threshold']]
    _,ap = coco_evaluate(gts, filtered, sizes, classes)
    assert abs(ap - point['ap50']) < 1e-11, (ap, point)
    tp = 0
    for c in classes:
        matches,_ = match_class([g for g in gts if g.category == c],
                                [p for p in filtered if p.category == c], .5)
        tp += sum(m.is_true_positive for m in matches)
    assert tp == point['tp'] and len(filtered)-tp == point['fp']
    return dict(ap50=ap,tp=tp,fp=len(filtered)-tp,independent_coco_replay=True)
