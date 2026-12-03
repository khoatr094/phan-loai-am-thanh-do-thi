import torch
from torch import nn
from .cnn_models import Classifier,CLASSES,FEATURES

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
