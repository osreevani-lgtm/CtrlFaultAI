import numpy as np,torch
from ctrlfaultai.data import synthetic,split,features,dwt,vmd,sequences
from ctrlfaultai.model import XLightDetect
from ctrlfaultai.igwo import optimize

def test_data():
    r=list(synthetic(groups=12,length=2048)); a,b,c=split(r,42); assert not set(x['id'] for x in a)&set(x['id'] for x in b+c); assert np.isfinite(features(r[0]['x'][:256],12000)).all(); assert sequences(r[0]).shape[1]==8

def test_model():
    m=XLightDetect(12); p,a=m(torch.randn(3,8,12),True); assert p.shape==(3,6); assert torch.allclose(a.sum(1),torch.ones(3)); p.sum().backward()

def test_optimizer():
    h,t=optimize(lambda h:(h['dropout'],{}),3,2); assert len(t)==6 and .1<=h['dropout']<=.5

def test_transforms():
    x=np.sin(np.arange(256)); assert abs(sum(np.sum(a*a) for a in dwt(x))-np.sum(x*x))<1e-8; u,w=vmd(x); assert u.shape==(3,256) and np.isfinite(u).all()
