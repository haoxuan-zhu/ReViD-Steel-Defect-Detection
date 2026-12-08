"""Paired full-context/crop training views with explicit GT identity and geometry."""
import os,random
import torch
from PIL import Image,ImageEnhance
from torchvision.transforms.functional import to_tensor
from rfdetr.datasets.transforms import Normalize
from rfdetr.training import RFDETRDataModule
from support import CONFIG


class SteelTransform:
    def __init__(self,training):
        self.training=training;self.normalize=Normalize()

    def resize(self,image,target,side):
        target=dict(target);w,h=image.size
        unit=CONFIG['transforms']['preserve_aspect_round_dimensions_to']
        factor=side/max(w,h);nw=max(unit,round(w*factor/unit)*unit);nh=max(unit,round(h*factor/unit)*unit)
        image=image.resize((nw,nh),Image.Resampling.BILINEAR)
        boxes=target['boxes']*torch.tensor([nw/w,nh/h,nw/w,nh/h])
        target.update(boxes=boxes,size=torch.tensor([nh,nw]),area=(boxes[:,2]-boxes[:,0])*(boxes[:,3]-boxes[:,1]))
        if self.training:target['orig_size']=torch.tensor([h,w])
        return self.normalize(to_tensor(image),target)

    def __call__(self,image,target):
        cfg=dict(CONFIG['transforms']);target=dict(target);boxes=target['boxes'].clone();w,h=image.size
        if not self.training:return self.resize(image,target,CONFIG['model']['resolution'])
        if os.getenv('STEEL_RF_ADMISSION')=='1':
            cfg.update(crop_probability=1.,native_crop_sides=[min(cfg['native_crop_sides'])],long_sides=[max(cfg['long_sides'])])
        # Shared transforms precede cropping, so neither GT identity nor the coordinate map is ambiguous.
        if random.random()<cfg['horizontal_flip']:
            image=image.transpose(Image.Transpose.FLIP_LEFT_RIGHT);boxes[:,[0,2]]=w-boxes[:,[2,0]]
        if random.random()<cfg['vertical_flip']:
            image=image.transpose(Image.Transpose.FLIP_TOP_BOTTOM);boxes[:,[1,3]]=h-boxes[:,[3,1]]
        if random.random()<cfg['photometric_probability']:
            image=ImageEnhance.Brightness(image).enhance(random.uniform(*cfg['brightness_range']))
            image=ImageEnhance.Contrast(image).enhance(random.uniform(*cfg['contrast_range']))
        target['boxes']=boxes
        context=image;full_target=dict(target);side=random.choice(cfg['long_sides'])
        cw,ch,left,top=w,h,0,0
        if random.random()<cfg['crop_probability']:
            native=random.choice(cfg['native_crop_sides']);cw,ch=min(native,w),min(native,h)
            if len(boxes) and random.random()<cfg['object_centered_fraction_of_crops']:
                box=boxes[random.randrange(len(boxes))];cx,cy=((box[:2]+box[2:])/2).tolist()
                left=round(max(0,min(w-cw,cx-cw/2+random.uniform(-cw/4,cw/4))))
                top=round(max(0,min(h-ch,cy-ch/2+random.uniform(-ch/4,ch/4))))
            else:left,top=random.randint(0,w-cw),random.randint(0,h-ch)
        image=image.crop((left,top,left+cw,top+ch))
        clipped=boxes-torch.tensor([left,top,left,top]);clipped[:,0::2].clamp_(0,cw);clipped[:,1::2].clamp_(0,ch)
        area=(clipped[:,2]-clipped[:,0])*(clipped[:,3]-clipped[:,1]);keep=area>0
        ids=torch.arange(len(boxes))[keep]
        visibility=area[keep]/((boxes[:,2]-boxes[:,0])*(boxes[:,3]-boxes[:,1]))[keep]
        student=dict(target,boxes=clipped[keep])
        for key in ('labels','area','iscrowd'):student[key]=target[key][keep]
        student_image,student=self.resize(image,student,side)
        teacher_image,teacher=self.resize(context,full_target,side)
        student['context']=dict(image=teacher_image,labels=teacher['labels'],boxes=teacher['boxes'],
            gt_ids=ids,visibility=visibility,window=torch.tensor([left/w,top/h,cw/w,ch/h],dtype=torch.float32))
        return student_image,student


class SteelData(RFDETRDataModule):
    def transfer_batch_to_device(self,batch,device,dataloader_idx):
        samples,targets=batch
        if not any('context' in target for target in targets):
            return super().transfer_batch_to_device(batch,device,dataloader_idx)
        assert all('context' in target for target in targets)
        contexts=[target['context'] for target in targets]
        ordinary=[{k:v for k,v in target.items() if k!='context'} for target in targets]
        samples,ordinary=super().transfer_batch_to_device((samples,ordinary),device,dataloader_idx)
        for target,context in zip(ordinary,contexts):
            target['context']={k:v.to(device,non_blocking=True) for k,v in context.items()}
        return samples,ordinary

    def setup(self,stage):
        super().setup(stage)
        for dataset,training in [(self._dataset_train,True),(self._dataset_val,False)]:
            if dataset is not None:
                assert dataset.cat2label=={i+1:i for i in range(9)}
                dataset._draft_size=None;dataset._transforms=SteelTransform(training)
