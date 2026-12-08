"""Qualified flip reuse with only the additional 3024 whole-image views."""
import torch
from PIL import Image
from torchvision.transforms.functional import to_tensor
from rfdetr.datasets.transforms import Normalize
from flip_engine import FlipReuseEngine


class ResizeLong:
    def __init__(self,side):self.side=side;self.normalize=Normalize()
    def __call__(self,image,target):
        target=dict(target);w,h=image.size;f=self.side/max(w,h)
        nw=max(56,round(w*f/56)*56);nh=max(56,round(h*f/56)*56)
        image=image.resize((nw,nh),Image.Resampling.BILINEAR)
        target['boxes']=target['boxes'].clone()*torch.tensor([nw/w,nh/h,nw/w,nh/h])
        target['size']=torch.tensor([nh,nw])
        target['area']=(target['boxes'][:,2]-target['boxes'][:,0])*(target['boxes'][:,3]-target['boxes'][:,1])
        return self.normalize(to_tensor(image),target)


class HighresEngine(FlipReuseEngine):
    def __init__(self,checkpoint):
        super().__init__(checkpoint,batch_size=1,workers=8)
        self.transform=ResizeLong(3024)
    def specs(self,image,name):
        for flip in ('I','H','V'):
            yield dict(image=image,name=name,flip=flip,view_id='whole/3024/'+flip,x=0,y=0)
