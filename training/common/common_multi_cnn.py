"""CNN4/ResCNN from scratch: seven labels plus an independently predicted 1/2/3 count."""
import json,hashlib
from pathlib import Path
import numpy as np
import torch
from torch import nn
from cnn_single_models import Classifier,CLASSES,FEATURES

class JointCNN(Classifier):
    def __init__(self,architecture):
        super().__init__(architecture)
        self.count_head=nn.Sequential(nn.LayerNorm(512),nn.Linear(512,64),nn.GELU(),nn.Dropout(.2),nn.Linear(64,3))
    def forward(self,x,augment=False,return_embedding=False):
        mel=self.features(x)
        if augment:
            for i in range(len(mel)):
                for dim,maximum in [(2,6),(3,16)]:
                    width=int(torch.randint(maximum+1,()).item());start=int(torch.randint(mel.shape[dim]-width+1,()).item())
                    sl=[slice(None)]*4;sl[0]=i;sl[dim]=slice(start,start+width);mel[tuple(sl)]=0
        h=self.network.features(mel);e=torch.cat([h.mean((-2,-1)),h.amax((-2,-1))],1)
        z=self.network.head(e);q=self.count_head(e)
        return (z,q,e) if return_embedding else (z,q)

def objective(z,q,y):
    bce=nn.functional.binary_cross_entropy_with_logits(z,y)
    ce=nn.functional.cross_entropy(q,y.sum(1).long()-1)
    return bce+.3*ce,bce,ce

def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def load_guard(folder,cksha):
    folder=Path(folder);p=folder/'ood_guard.json'
    if not p.exists():return None
    c=json.loads(p.read_text());assert c['checkpoint_sha256']==cksha and c['classes']==CLASSES
    if not c['validation_passed']:return None
    assert sha(folder/'ood_guard.npz')==c['artifact_sha256']
    with np.load(folder/'ood_guard.npz') as f:w={k:f[k].copy() for k in f.files}
    return c,w
def guard_score(e,artifact):
    c,w=artifact
    return ((e.astype('float64')-w['mean'])/w['scale'])@w['coefficient']+w['intercept'][0]
