"""Frozen 035 native/Gamma/tiles, 3024-large and CLAHE fresh inference."""
import argparse,time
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
    raise RuntimeError('Intermediate test/export disabled until final nine-class freeze')
    p=argparse.ArgumentParser()
    for field in ('manifest','output','weights'):p.add_argument('--'+field,type=Path,required=True)
    a=p.parse_args();config=read(ROOT/'configs/inference.json')
    assert sha(a.weights)==config['checkpoint_sha256']
    files=[Path(p) for p in read(a.manifest)];a.output.mkdir(parents=True,exist_ok=False)
    engines=[];rows=[];processed=[];input_records=[];start=time.time()
    try:
        normal=FlipReuseEngine(a.weights,batch_size=1,workers=4);engines.append(normal)
        high=HighresEngine(a.weights);engines.append(high)
        clahe=ClaheEngine(a.weights);engines.append(clahe)
        for path in files:
            with Image.open(path) as im:image=np.asarray(im.convert('RGB'))
            h,w=image.shape[:2];name=path.stem
            # Preserve original generation, concatenation and class-filtering order.
            extra=high.complete(image,name) if max(h,w)>2048 else []
            extra+=clahe.complete(image,name)
            base=normal.complete(image,name)
            final=postprocess(base+extra,name,(w,h),config)
            rows.extend(export_rows(final,path.name,(w,h),config['classes']))
            processed.append(path.name)
            input_records.append(dict(name=path.name,sha256=sha(path),width=w,height=h))
            save(a.output/'progress.json',dict(images=len(processed),total=len(files),predictions=len(rows),seconds=time.time()-start))
            print(f'{len(processed)}/{len(files)} {path.name} {len(final)}',flush=True)
        save(a.output/'result.json',dict(processed=processed,predictions=rows,inputs=input_records,peak_memory_bytes=torch.cuda.max_memory_allocated()))
    finally:
        for engine in engines:engine.close()

if __name__=='__main__':main()
