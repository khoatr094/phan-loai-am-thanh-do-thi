import itertools
import numpy as np
import torch
from torch import nn
from ._vendor.beats.BEATs import BEATs, BEATsConfig
STATES=np.array([[int(j in group) for j in range(7)] for k in (1,2) for group in itertools.combinations(range(7),k)],dtype=np.int64)
LABEL_MODES=['Tự động','Biết có 1 lớp','Biết có 2 lớp','Biết có 3 lớp']
class BEATsClassifier(nn.Module):
    def __init__(self,cfg):
        super().__init__();cfg=dict(cfg);cfg['finetuned_model']=False;cfg['encoder_layerdrop']=0.
        self.beats=BEATs(BEATsConfig(cfg));dim=int(cfg['encoder_embed_dim'])
        self.attention=nn.Sequential(nn.Linear(dim,128),nn.Tanh(),nn.Linear(128,1))
        self.head=nn.Sequential(nn.LayerNorm(dim),nn.Dropout(.2),nn.Linear(dim,7))

    def embedding(self,audio):
        features,mask=self.beats.extract_features(audio.float())
        scores=self.attention(features).squeeze(-1)
        if mask is not None:scores=scores.masked_fill(mask,-1e4)
        return (features*torch.softmax(scores,1).unsqueeze(-1)).sum(1)

    def forward(self,audio):return self.head(self.embedding(audio))

def choose(logits,thresholds,label_mode='Tự động',max_labels=2):
    z=np.atleast_2d(logits)
    if label_mode not in LABEL_MODES or max_labels not in (2,3):raise ValueError('Chọn chế độ số nhãn hợp lệ.')
    if label_mode=='Tự động':
        t=np.clip(np.asarray(thresholds),1e-6,1-1e-6)
        states=STATES if max_labels==2 else np.array([[int(j in group) for j in range(7)] for k in (1,2,3) for group in itertools.combinations(range(7),k)],dtype=int)
        return states[np.argmax((z-np.log(t/(1-t)))@states.T,axis=1)]
    n=int(label_mode.split()[2])
    if n>max_labels:raise ValueError('Checkpoint này chưa hỗ trợ 3 nhãn.')
    p=np.zeros_like(z,dtype=int);order=np.argsort(-z,axis=1,kind='stable')[:,:n]
    np.put_along_axis(p,order,1,axis=1);return p

def active_rms(x):
    x=np.asarray(x,dtype=np.float64)
    padded=np.pad(x,(0,(-len(x))%320));energy=np.mean(padded.reshape(-1,320)**2,axis=1)
    db=10*np.log10(np.maximum(energy,1e-20));mask=(energy>0)&(db>=max(-60.,float(db.max())-30.))
    return float(np.sqrt(energy[mask].mean())) if mask.any() else 0.

def mix_sources(a,b,percent=50):
    """Equal active-RMS sources at 50%; zero-pad short source, no repeat."""
    a=np.asarray(a,dtype=np.float64);b=np.asarray(b,dtype=np.float64);weight=float(percent)/100
    if not 0<=weight<=1 or not len(a) or not len(b):raise ValueError('Hai nguồn không rỗng, tỷ lệ từ 0 đến 100%.')
    if not np.isfinite(a).all() or not np.isfinite(b).all():raise ValueError('Nguồn chứa NaN/Inf.')
    length=max(len(a),len(b))
    # Endpoints are a true single source; do not require the unused source to be audible.
    if weight==1:return np.pad(a,(0,length-len(a))).astype('float32')
    if weight==0:return np.pad(b,(0,length-len(b))).astype('float32')
    ra=active_rms(a);rb=active_rms(b)
    if min(ra,rb)<1e-12:raise ValueError('Một nguồn im lặng; không thể cân RMS để trộn.')
    z=(2*weight*.1/ra)*np.pad(a,(0,length-len(a)))+(2*(1-weight)*.1/rb)*np.pad(b,(0,length-len(b)))
    z*=min(1.,10**(-1/20)/max(1e-20,float(abs(z).max())))
    return z.astype('float32')
