"""Multi-view inference with native/Gamma/tiles, high-resolution and CLAHE views."""
# 模块说明：单 GPU 分片：读取原图、生成各视图、执行逐类后处理并记录每张输入的处理情况。
import argparse,time,gzip,json
from pathlib import Path
import numpy as np
from PIL import Image
import torch
from support import ROOT,read,save,sha
from flip_engine import FlipReuseEngine
from highres_engine import HighresEngine
from clahe_engine import ClaheEngine
from postprocess import postprocess,export_rows

def main():
    p=argparse.ArgumentParser()
    for field in ('manifest','output','weights'):p.add_argument('--'+field,type=Path,required=True)
    p.add_argument('--expected-weight-sha256',help='Identity supplied by the explicit retrained-weight entry')
    p.add_argument('--config',required=True,type=Path);p.add_argument('--save-raw',action='store_true')
    a=p.parse_args();config=read(a.config)
    weight_digest=sha(a.weights)
    assert weight_digest==(a.expected_weight_sha256 or config['checkpoint_sha256'])
    files=[Path(p) for p in read(a.manifest)];a.output.mkdir(parents=True,exist_ok=False)
    engines=[];rows=[];processed=[];input_records=[];start=time.time()
    try:
        normal=FlipReuseEngine(a.weights,batch_size=1,workers=4);engines.append(normal)
        high=HighresEngine(a.weights);engines.append(high)
        clahe=ClaheEngine(a.weights);engines.append(clahe)
        for path in files:
            with Image.open(path) as im:image=np.asarray(im.convert('RGB'))
            h,w=image.shape[:2];name=path.stem
            # Keep view generation, concatenation and class filtering in order.
            extra=high.complete(image,name) if max(h,w)>2048 else []
            extra+=clahe.complete(image,name)
            base=normal.complete(image,name)
            raw=base+extra
            if a.save_raw:
                folder=a.output/'raw';folder.mkdir(exist_ok=True)
                with gzip.open(folder/(name+'.json.gz'),'wt',encoding='utf8',compresslevel=3) as f:
                    json.dump(dict(image_id=name,size=[w,h],input_sha256=sha(path),checkpoint_sha256=weight_digest,rows=raw),f,separators=(',',':'))
            final=postprocess(raw,name,(w,h),config)
            rows.extend(export_rows(final,path.name,(w,h),config['classes']))
            processed.append(path.name)
            input_records.append(dict(name=path.name,sha256=sha(path),width=w,height=h))
            save(a.output/'progress.json',dict(images=len(processed),total=len(files),predictions=len(rows),seconds=time.time()-start))
            print(f'{len(processed)}/{len(files)} {path.name} {len(final)}',flush=True)
        save(a.output/'result.json',dict(processed=processed,predictions=rows,inputs=input_records,peak_memory_bytes=torch.cuda.max_memory_allocated()))
    finally:
        for engine in engines:engine.close()

if __name__=='__main__':main()
