"""One fixed CLAHE whole-image view family; no box geometry changes."""
import cv2
import numpy as np
from flip_engine import FlipReuseEngine


def enhance(image):
    assert image.dtype==np.uint8 and image.ndim==3 and image.shape[2]==3
    operator=cv2.createCLAHE(clipLimit=2.0,tileGridSize=(8,8))
    if np.array_equal(image[:,:,0],image[:,:,1]) and np.array_equal(image[:,:,1],image[:,:,2]):
        return np.repeat(operator.apply(image[:,:,0])[:,:,None],3,axis=2)
    lab=cv2.cvtColor(image,cv2.COLOR_RGB2LAB)
    lab[:,:,0]=operator.apply(lab[:,:,0])
    return cv2.cvtColor(lab,cv2.COLOR_LAB2RGB)


class ClaheEngine(FlipReuseEngine):
    def __init__(self,checkpoint):super().__init__(checkpoint,batch_size=1,workers=8)

    def specs(self,image,name):
        view=enhance(image)
        for flip in ('I','H','V'):
            # The frozen fusion implementation names its photometric family gamma*.
            yield dict(image=view,name=name,flip=flip,view_id='gamma_clahe2/'+flip,x=0,y=0)


def probe():
    samples=[np.zeros((33,57,3),np.uint8),np.full((33,57,3),128,np.uint8),
        np.repeat(np.arange(57,dtype=np.uint8)[None,:,None],33,axis=0).repeat(3,axis=2),
        np.random.default_rng(139).integers(0,256,(35,59,3),dtype=np.uint8)]
    for sample in samples:
        original=sample.copy();a=enhance(sample);b=enhance(sample)
        assert a.shape==sample.shape and a.dtype==np.uint8
        assert np.array_equal(a,b) and np.array_equal(sample,original)
