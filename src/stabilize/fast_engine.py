"""Shape-bucketed RF inference with bounded parallel CPU preprocessing.

Uses the frozen preprocessing, model, precision, view sequence and decoder.
No mixed-shape padding; reject numerical drift before production use.
"""
from collections import deque
from concurrent.futures import ThreadPoolExecutor
import cv2
import numpy as np
import torch
from PIL import Image
from rfdetr.utilities.tensors import nested_tensor_from_tensor_list
from rf_inference import Engine


class FastEngine(Engine):
    def __init__(self, checkpoint, batch_size=4, workers=4):
        super().__init__(checkpoint)
        self.batch_size = batch_size
        self.workers = workers
        self.model_calls = 0
        torch.set_num_threads(1)
        self.pool = ThreadPoolExecutor(max_workers=workers)

    def close(self):
        self.pool.shutdown(wait=True)

    def specs(self, image, name):
        h, w = image.shape[:2]
        def ihv(view, tag, x=0, y=0):
            for flip in ('I', 'H', 'V'):
                yield dict(image=view, name=name, flip=flip, view_id=tag+'/'+flip, x=x, y=y)
        yield from ihv(image, 'whole')
        for gamma in (.7, 1.4):
            lut = np.round((np.arange(256, dtype=np.float64)/255.)**gamma*255).astype(np.uint8)
            yield from ihv(cv2.LUT(image, lut), f'gamma{gamma}')
        if max(h, w) > 2048:
            tw, th = min(w, 2048), min(h, 2048)
            for y in sorted({0, h-th}):
                for x in sorted({0, (w-tw)//2, w-tw}):
                    yield from ihv(image[y:y+th, x:x+tw], f'tile{x}_{y}', x, y)

    def prepare(self, spec):
        image = spec['image']; h, w = image.shape[:2]
        if spec['flip'] != 'I':
            image = cv2.flip(image, 1 if spec['flip'] == 'H' else 0)
        target = dict(boxes=torch.empty(0, 4), labels=torch.empty(0, dtype=torch.long),
                      area=torch.empty(0), iscrowd=torch.empty(0, dtype=torch.long),
                      orig_size=torch.tensor([h, w]))
        tensor, _ = self.transform(Image.fromarray(np.ascontiguousarray(image)), target)
        metadata = {k:v for k,v in spec.items() if k != 'image'}
        return metadata, tensor, (h, w)

    def prepared(self, specs):
        iterator = iter(specs); pending = deque()
        for _ in range(2*max(self.batch_size, self.workers)):
            try: spec = next(iterator)
            except StopIteration: break
            pending.append(self.pool.submit(self.prepare, spec))
        while pending:
            value = pending.popleft().result()
            try: spec = next(iterator)
            except StopIteration: pass
            else: pending.append(self.pool.submit(self.prepare, spec))
            yield value

    @torch.inference_mode()
    def forward_batch(self, batch):
        shape = batch[0][1].shape
        assert all(t.shape == shape for _, t, _ in batch), 'Mixed-shape padding forbidden'
        samples = nested_tensor_from_tensor_list([t for _,t,_ in batch]).to('cuda')
        with torch.autocast('cuda', dtype=torch.bfloat16):
            outputs = self.model(samples)
            results = self.postprocess(outputs, torch.tensor([hw for _,_,hw in batch], device='cuda'))
        boxes = torch.stack([r['boxes'] for r in results]).detach().float().cpu()
        scores = torch.stack([r['scores'] for r in results]).detach().float().cpu()
        labels = torch.stack([r['labels'] for r in results]).detach().cpu()
        assert torch.isfinite(boxes).all() and torch.isfinite(scores).all()
        self.calls += len(batch); self.model_calls += 1
        decoded = []
        for (spec,_,(h,w)), bb,ss,ll in zip(batch, boxes.tolist(), scores.tolist(), labels.tolist()):
            rows = []
            for b,s,c in zip(bb,ss,ll):
                assert 0<=c<=9 and 0<=s<=1
                if c == 9 or s < .0001: continue
                x,y,x2,y2 = b
                x=max(0,min(w,x)); x2=max(0,min(w,x2)); y=max(0,min(h,y)); y2=max(0,min(h,y2))
                if x2>x and y2>y:
                    rows.append(dict(image_id=spec['name'],category_id=c+1,bbox=[x,y,x2-x,y2-y],score=s))
            decoded.append((spec, rows, (h,w)))
        return decoded

    def infer_specs(self, specs):
        batch=[]
        for entry in self.prepared(specs):
            if batch and (entry[1].shape!=batch[0][1].shape or len(batch)==self.batch_size):
                yield from self.forward_batch(batch);batch=[]
            batch.append(entry)
        if batch: yield from self.forward_batch(batch)

    def complete(self, image, name):
        self.last_views=[]; rows=[]
        for spec,pred,(h,w) in self.infer_specs(self.specs(image,name)):
            self.last_views.append(dict(view_id=spec['view_id'],predictions=len(pred)))
            for row in pred:
                x,y,bw,bh=row['bbox']
                if spec['flip']=='H':x=w-x-bw
                if spec['flip']=='V':y=h-y-bh
                assert min(x,y)>=-.001 and x+bw<=w+.001 and y+bh<=h+.001
                rows.append(dict(row,bbox=[max(x,0)+spec['x'],max(y,0)+spec['y'],bw,bh],view_id=spec['view_id']))
        return rows

    def native_many(self, inputs):
        specs=(dict(image=image,name=name,flip='I',view_id='whole/I',x=0,y=0) for name,image in inputs)
        return {spec['name']:rows for spec,rows,_ in self.infer_specs(specs)}
