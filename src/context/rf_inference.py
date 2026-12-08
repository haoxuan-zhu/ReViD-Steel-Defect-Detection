"""Selected RF EMA with the identical native validation preprocessing."""
import cv2
import numpy as np
import torch
from PIL import Image
from rfdetr.training import RFDETRModelModule
from rfdetr.utilities.tensors import nested_tensor_from_tensor_list
from support import configs,sha
from data import SteelTransform


class Engine:
    def __init__(self,checkpoint):
        torch.set_num_threads(4)
        mc,tc=configs();mc.pretrain_weights=None;mc.gradient_checkpointing=False
        module=RFDETRModelModule(mc,tc)
        payload=torch.load(checkpoint,map_location='cpu',weights_only=False)
        module.model.load_state_dict(payload['model'],strict=True)
        self.model=module.model.cuda().eval();self.postprocess=module.postprocess.cuda().eval()
        self.transform=SteelTransform(False);self.sha=sha(checkpoint);self.calls=0;self.last_views=[]

    @torch.inference_mode()
    def single(self,image,name):
        h,w=image.shape[:2]
        target=dict(boxes=torch.empty(0,4),labels=torch.empty(0,dtype=torch.long),area=torch.empty(0),
                    iscrowd=torch.empty(0,dtype=torch.long),orig_size=torch.tensor([h,w]))
        tensor,_=self.transform(Image.fromarray(np.ascontiguousarray(image)),target)
        samples=nested_tensor_from_tensor_list([tensor]).to('cuda')
        with torch.autocast('cuda',dtype=torch.bfloat16):
            outputs=self.model(samples)
            result=self.postprocess(outputs,torch.tensor([[h,w]],device='cuda'))[0]
        boxes=result['boxes'].detach().float().cpu();scores=result['scores'].detach().float().cpu();labels=result['labels'].cpu()
        assert torch.isfinite(boxes).all() and torch.isfinite(scores).all();self.calls+=1
        rows=[]
        for b,s,c in zip(boxes.tolist(),scores.tolist(),labels.tolist()):
            assert 0<=c<=9 and 0<=s<=1
            if c == 9 or s<.0001:continue
            x,y,x2,y2=b;x=max(0,min(w,x));x2=max(0,min(w,x2));y=max(0,min(h,y));y2=max(0,min(h,y2))
            if x2>x and y2>y:rows.append(dict(image_id=name,category_id=c+1,bbox=[x,y,x2-x,y2-y],score=s))
        return rows

    def ihv(self,image,name,tag):
        h,w=image.shape[:2];rows=[]
        for flip in ('I','H','V'):
            view=image if flip=='I' else cv2.flip(image,1 if flip=='H' else 0)
            pred=self.single(view,name);view_id=tag+'/'+flip
            self.last_views.append(dict(view_id=view_id,predictions=len(pred)))
            for r in pred:
                x,y,bw,bh=r['bbox']
                if flip=='H':x=w-x-bw
                if flip=='V':y=h-y-bh
                assert min(x,y)>=-.001 and x+bw<=w+.001 and y+bh<=h+.001
                rows.append(dict(r,bbox=[max(x,0),max(y,0),bw,bh],view_id=view_id))
        return rows

    def complete(self,image,name):
        self.last_views=[];h,w=image.shape[:2];rows=self.ihv(image,name,'whole')
        for gamma in (.7,1.4):
            lut=np.round((np.arange(256,dtype=np.float64)/255.)**gamma*255).astype(np.uint8)
            rows.extend(self.ihv(cv2.LUT(image,lut),name,f'gamma{gamma}'))
        if max(h,w)>2048:
            tw,th=min(w,2048),min(h,2048)
            for y in sorted({0,h-th}):
                for x in sorted({0,(w-tw)//2,w-tw}):
                    for r in self.ihv(image[y:y+th,x:x+tw],name,f'tile{x}_{y}'):
                        bx,by,bw,bh=r['bbox'];rows.append(dict(r,bbox=[bx+x,by+y,bw,bh]))
        return rows
