# 模块说明：本地评价代理：八类 micro P/R、COCO AP50，以及 0.2/0.6/0.2 加权总分。
from pathlib import Path
from collections import defaultdict
from contextlib import redirect_stdout
import io, math
import numpy as np
from build_yolo_dataset import CLASSES
from evaluate_detections import GroundTruth, Prediction, match_class
ROUND2_CLASSES=tuple(c for c in CLASSES if c!='qilie')
def source_prediction(row, allowed):
    sid = Path(str(row['image_id'])).stem
    cid = int(row['category_id'])
    x, y, w, h = map(float, row['bbox'])
    score = float(row['score'])
    if sid not in allowed or cid != row['category_id'] or not 1 <= cid <= len(CLASSES):
        raise ValueError('Unexpected source/category')
    if not all(math.isfinite(v) for v in (x, y, w, h, score)) or w < 0 or h < 0 or not 0 <= score <= 1:
        raise ValueError('Invalid source detection')
    # Preserve zero-area boxes as false positives, matching the prior audit.
    return Prediction(sid, CLASSES[cid-1], (x, y, x+w, y+h), score)
def native_rows(predictions):
    return [dict(image_id=p.image_id, category_id=CLASSES.index(p.category) + 1,
                 bbox=[p.bbox[0], p.bbox[1], p.bbox[2]-p.bbox[0], p.bbox[3]-p.bbox[1]], score=p.score)
            for p in predictions]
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
# P/R 使用 IoU=0.5 同类匹配；AP50 使用 COCO 101 点且每类每图最多 100 个候选。
def metrics(gts,rows,sizes,threshold=.01616):
    gts=[g for g in gts if g.category in ROUND2_CLASSES]
    preds=[source_prediction(r,set(sizes)) for r in rows]
    preds=[p for p in preds if p.category in ROUND2_CLASSES and p.score>=threshold
           and p.bbox[2]>p.bbox[0] and p.bbox[3]>p.bbox[1]]
    ev,ap=coco_evaluate(gts,preds,sizes,ROUND2_CLASSES)
    per_class={};tp=0
    for i,c in enumerate(ROUND2_CLASSES):
        gg=[g for g in gts if g.category==c];pp=[p for p in preds if p.category==c]
        matched,_=match_class(gg,pp,.5);ct=sum(m.is_true_positive for m in matched);tp+=ct
        values=ev.eval['precision'][0,:,i,0,0]
        valid=values[values>=0]
        per_class[c]=dict(gt=len(gg),tp=ct,fp=len(pp)-ct,fn=len(gg)-ct,
            precision=ct/len(pp) if pp else 0.,recall=ct/len(gg) if gg else None,
            ap50=float(valid.mean()) if len(valid) else None)
    precision=tp/len(preds) if preds else 0.;recall=tp/len(gts) if gts else 0.
    empty=set(sizes)-{g.image_id for g in gts}
    empty_fp=sum(p.image_id in empty for p in preds)
    return dict(images=len(sizes),gt=len(gts),tp=tp,fp=len(preds)-tp,fn=len(gts)-tp,
        precision=precision,recall=recall,ap50=ap,score=100*(.2*precision+.6*recall+.2*ap),
        threshold=threshold,empty_images=len(empty),empty_fp=empty_fp,
        empty_fp_per_image=empty_fp/len(empty) if empty else None,per_class=per_class)
