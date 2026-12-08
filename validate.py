"""Recreate the fixed labelled validation inputs and evaluate frozen predictions."""
# 模块说明：按固定来源和裁剪清单重建带标注验证集，使用冻结推理方案计算本地指标。
import argparse
from collections import defaultdict
import hashlib,json,os,subprocess,sys
from pathlib import Path
ROOT=Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT/'src'))
from common import read,save,sha,ground_truths
from evaluate_detections import GroundTruth
from semifinal_metrics import metrics,ROUND2_CLASSES

# 先核对 640 来源图身份，再按原像素区域生成 1280 裁剪；裁剪不属于额外独立来源。
def prepare(data, folder=None):
    from PIL import Image
    data=Path(data).resolve()
    signatures=read(ROOT/'splits/validation_inputs.json')
    names=[r['source'] for r in signatures]
    gts,sizes=ground_truths(data,names);by_source=defaultdict(list)
    for g in gts:by_source[g.image_id].append(g)
    for r in signatures:
        path=data/(r['source']+'.jpg')
        assert sha(path)==r['image_sha256'] and sha(path.with_suffix('.xml'))==r['xml_sha256'],path.name
        if folder: (folder/path.name).symlink_to(path)
    crops=read(ROOT/'references/crop_manifest.json')
    pixels=read(ROOT/'references/crop_pixels.json')
    for filename,record in crops.items():
        n=Path(filename).stem;source=record['source'];left,top,right,bottom=record['crop_xyxy']
        width,height=right-left,bottom-top
        assert (width,height)==(record['width'],record['height'])
        with Image.open(data/(source+'.jpg')) as im:
            crop=im.crop((left,top,right,bottom));expected=pixels[filename]
            assert crop.mode==expected['mode'] and list(crop.size)==expected['size']
            assert hashlib.sha256(crop.tobytes()).hexdigest()==expected['pixels_sha256'],filename
            if folder:crop.save(folder/filename,compress_level=3)
        sizes[n]=(width,height)
        for g in by_source[source]:
            x,y,x2,y2=g.bbox
            box=(max(0,x-left),max(0,y-top),min(width,x2-left),min(height,y2-top))
            if box[2]>box[0] and box[3]>box[1]:
                gts.append(GroundTruth(n+'|'+g.uid,n,g.category,box,min(box[2]-box[0],box[3]-box[1])))
    gts=[g for g in gts if g.category in ROUND2_CLASSES]
    assert len(sizes)==1920 and len(gts)==1920
    return gts,sizes

# 将赛事 xyxy 转为内部 xywh，再使用带标注本地验证集重算指标，不以 JSON 哈希作质量门槛。
def evaluate(run,gts,sizes):
    receipt=read(run/'run.json');payload=read(run/'submission.json')
    assert {Path(n).stem for n in receipt['processed']}==set(sizes)
    from verify_output import check
    errors,complete=check(payload,receipt,receipt['processed'],list(ROUND2_CLASSES))
    if errors or not complete:raise ValueError(errors)
    rows=[]
    for r in payload:
        x,y,x2,y2=r['bbox']
        rows.append(dict(image_id=Path(r['image_id']).stem,category_id=ROUND2_CLASSES.index(r['category_name'])+1,bbox=[x,y,x2-x,y2-y],score=r['score']))
    actual=metrics(gts,rows,sizes,0.)
    expected=read(ROOT/'references/validation_metrics.json')
    save(run/'validation_metrics.json',dict(metrics=actual,reference=expected,
        differences={k:actual[k]-expected[k] for k in ('score','precision','recall','ap50','tp','fp','fn')},
        comparison='same labelled set and evaluator; numerical differences require review, not a JSON hash gate'))
    return actual

def main():
    p=argparse.ArgumentParser();p.add_argument('--data',required=True,type=Path)
    p.add_argument('--output',type=Path);p.add_argument('--devices',default='auto')
    p.add_argument('--check-data-only',action='store_true');p.add_argument('--existing-run',type=Path)
    p.add_argument('--config',type=Path,default=ROOT/'configs/inference.json')
    p.add_argument('--save-raw',action='store_true')
    p.add_argument('--weights',type=Path,help='Evaluate a retrained weight with the frozen inference recipe')
    a=p.parse_args()
    if a.check_data_only:
        gts,sizes=prepare(a.data);print(json.dumps(dict(status='passed',images=len(sizes),gt=len(gts),source_images=640,crop_pixels_verified=1280)));return
    if a.existing_run:
        gts,sizes=prepare(a.data);print(json.dumps(evaluate(a.existing_run.resolve(),gts,sizes)));return
    if a.output is None:p.error('--output is required for new validation inference')
    out=a.output.resolve();out.mkdir(parents=True,exist_ok=False)
    images=out/'images';images.mkdir()
    gts,sizes=prepare(a.data,images)
    command=[sys.executable,str(ROOT/'predict.py'),'--input',str(images),'--output',str(out/'predict'),'--devices',a.devices,'--config',str(a.config.resolve())]
    if a.save_raw:command+=['--save-raw']
    if a.weights is not None:command+=['--weights',str(a.weights.resolve())]
    subprocess.run(command,check=True)
    print(json.dumps(evaluate(out/'predict',gts,sizes)))

if __name__=='__main__':main()
