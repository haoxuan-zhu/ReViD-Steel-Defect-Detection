"""Crop before resizing; no low-resolution COCO crop hop or JPEG drafting."""
# 模块说明：训练在原始像素上裁剪后再缩放；验证关闭随机增强，保留相同归一化约定。
import random
import os
import numpy as np
import torch
from PIL import Image, ImageEnhance
from torchvision.transforms.functional import to_tensor
from rfdetr.datasets.transforms import Normalize
from rfdetr.training import RFDETRDataModule
from support import CONFIG


class SteelTransform:
    def __init__(self, training):
        self.training = training
        self.normalize = Normalize()

    # 裁剪、翻转和缩放同步变换框；裁剪后面积为零的框及其标签一同移除。
    def __call__(self, image, target):
        cfg = dict(CONFIG['transforms']); target = dict(target)
        if self.training and os.environ.get('STEEL_RF_ADMISSION')=='1':
            cfg.update(crop_probability=1.,native_crop_sides=[2048],long_sides=[max(CONFIG['transforms']['long_sides'])])
        boxes = target['boxes'].clone(); w,h = image.size
        if self.training and random.random() < cfg['crop_probability']:
            side = random.choice(cfg['native_crop_sides']); cw,ch = min(side,w),min(side,h)
            if len(boxes) and random.random() < cfg['object_centered_fraction_of_crops']:
                box = boxes[random.randrange(len(boxes))]
                cx,cy = (box[:2]+box[2:]).tolist(); cx/=2;cy/=2
                left = round(max(0,min(w-cw,cx-cw/2+random.uniform(-cw/4,cw/4))))
                top = round(max(0,min(h-ch,cy-ch/2+random.uniform(-ch/4,ch/4))))
            else:
                left,top = random.randint(0,w-cw),random.randint(0,h-ch)
            image = image.crop((left,top,left+cw,top+ch))
            boxes -= torch.tensor([left,top,left,top]); boxes[:,0::2].clamp_(0,cw);boxes[:,1::2].clamp_(0,ch)
            keep = (boxes[:,2] > boxes[:,0]) & (boxes[:,3] > boxes[:,1])
            boxes = boxes[keep]
            for k in ('labels','area','iscrowd'): target[k] = target[k][keep]
            w,h = cw,ch
        if self.training:
            if random.random() < cfg['horizontal_flip']:
                image = image.transpose(Image.Transpose.FLIP_LEFT_RIGHT)
                boxes[:,[0,2]] = w-boxes[:,[2,0]]
            if random.random() < cfg['vertical_flip']:
                image = image.transpose(Image.Transpose.FLIP_TOP_BOTTOM)
                boxes[:,[1,3]] = h-boxes[:,[3,1]]
            if random.random() < cfg['photometric_probability']:
                image = ImageEnhance.Brightness(image).enhance(random.uniform(*cfg['brightness_range']))
                image = ImageEnhance.Contrast(image).enhance(random.uniform(*cfg['contrast_range']))
        side = random.choice(cfg['long_sides']) if self.training else CONFIG['model']['resolution']
        # Explicit dimension rounding avoids implicit masked padding changing the box scale.
        unit=cfg['preserve_aspect_round_dimensions_to']
        factor = side/max(w,h); nw=max(unit,round(w*factor/unit)*unit);nh=max(unit,round(h*factor/unit)*unit)
        image = image.resize((nw,nh),Image.Resampling.BILINEAR)
        boxes *= torch.tensor([nw/w,nh/h,nw/w,nh/h])
        target['boxes'] = boxes; target['size'] = torch.tensor([nh,nw])
        target['area'] = (boxes[:,2]-boxes[:,0])*(boxes[:,3]-boxes[:,1])
        if self.training: target['orig_size'] = torch.tensor([h,w])
        return self.normalize(to_tensor(image),target)


class SteelData(RFDETRDataModule):
    # 关闭 JPEG 草稿式降采样，确保训练和验证从原始解码像素开始。
    def setup(self, stage):
        super().setup(stage)
        for dataset, training in [(self._dataset_train,True),(self._dataset_val,False)]:
            if dataset is not None:
                assert dataset.cat2label == {i+1:i for i in range(9)}
                dataset._draft_size = None
                dataset._transforms = SteelTransform(training)
