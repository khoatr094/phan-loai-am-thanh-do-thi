"""Portable single-label models. No old checkpoints or application imports."""
import numpy as np
import torch
from torch import nn
import librosa

CLASSES = ['car_horn','children_playing','dog_bark','gun_shot','jackhammer','siren','street_music']
FEATURES = dict(sr=16000, samples=64000, n_fft=512, win_length=400, hop_length=160,
                n_mels=64, fmin=30, fmax=8000, power=2, center=True, log_floor=1e-10)

class LogMel(nn.Module):
    def __init__(self):
        super().__init__()
        self.register_buffer('window',torch.hann_window(FEATURES['win_length']))
        self.register_buffer('mel',torch.tensor(librosa.filters.mel(sr=16000,n_fft=512,n_mels=64,fmin=30,fmax=8000)))

    def forward(self,x):
        # FP32 transform on CPU or CUDA; fixed absolute power reference, no clip-wise normalization.
        spectrum=torch.stft(x.float(),n_fft=512,hop_length=160,win_length=400,
                            window=self.window,center=True,return_complex=True).abs().square()
        return (10*torch.log10(torch.matmul(self.mel,spectrum).clamp_min(1e-10))).unsqueeze(1)

class ResidualBlock(nn.Module):
    def __init__(self,cin,cout,stride=1):
        super().__init__()
        self.main=nn.Sequential(nn.Conv2d(cin,cout,3,stride,1,bias=False),nn.BatchNorm2d(cout),nn.ReLU(),
                                nn.Conv2d(cout,cout,3,1,1,bias=False),nn.BatchNorm2d(cout))
        self.skip=nn.Identity() if cin==cout and stride==1 else nn.Sequential(nn.Conv2d(cin,cout,1,stride,bias=False),nn.BatchNorm2d(cout))
    def forward(self,x):return torch.relu(self.main(x)+self.skip(x))

class CNN4(nn.Module):
    """Four convolution blocks with spatial pooling; a new, versioned CNN4 adaptation."""
    def __init__(self):
        super().__init__();blocks=[];cin=1
        for cout in [32,64,128,256]:
            blocks += [nn.Conv2d(cin,cout,3,padding=1,bias=False),nn.BatchNorm2d(cout),nn.ReLU(),
                       nn.Conv2d(cout,cout,3,padding=1,bias=False),nn.BatchNorm2d(cout),nn.ReLU(),
                       nn.AvgPool2d(2),nn.Dropout2d(.1)]
            cin=cout
        self.features=nn.Sequential(*blocks)
        self.head=nn.Sequential(nn.Dropout(.4),nn.Linear(512,7))
    def forward(self,x):
        x=self.features(x)
        return self.head(torch.cat([x.mean((-2,-1)),x.amax((-2,-1))],1))

class ResCNN(nn.Module):
    """Residual CNN, not torchvision ResNet or a pretrained ImageNet network."""
    def __init__(self):
        super().__init__()
        self.features=nn.Sequential(nn.Conv2d(1,32,5,2,2,bias=False),nn.BatchNorm2d(32),nn.ReLU(),
            ResidualBlock(32,32),ResidualBlock(32,64,2),ResidualBlock(64,128,2),ResidualBlock(128,256,2))
        self.head=nn.Sequential(nn.Dropout(.4),nn.Linear(512,7))
    def forward(self,x):
        x=self.features(x)
        return self.head(torch.cat([x.mean((-2,-1)),x.amax((-2,-1))],1))

class Classifier(nn.Module):
    def __init__(self,architecture):
        super().__init__()
        if architecture not in ('cnn4','rescnn'):raise ValueError(architecture)
        self.architecture=architecture;self.frontend=LogMel()
        self.register_buffer('mean',torch.zeros(1,1,64,1))
        self.register_buffer('std',torch.ones(1,1,64,1))
        self.network=CNN4() if architecture=='cnn4' else ResCNN()
    def features(self,x):return (self.frontend(x)-self.mean)/self.std.clamp_min(1e-4)
    def forward(self,x,augment=False):
        z=self.features(x)
        if augment:
            # Mask only small regions, train only. No mixup, waveform mixing, or repetition.
            for i in range(len(z)):
                for dim,maximum in [(2,6),(3,16)]:
                    width=int(torch.randint(maximum+1,()).item())
                    start=int(torch.randint(z.shape[dim]-width+1,()).item())
                    sl=[slice(None)]*4;sl[0]=i;sl[dim]=slice(start,start+width);z[tuple(sl)]=0
        return self.network(z)

def load_for_app(checkpoint,device='cpu'):
    ck=torch.load(checkpoint,map_location='cpu',weights_only=False)
    assert ck['classes']==CLASSES and ck['features']==FEATURES and ck['task']=='single_label'
    model=Classifier(ck['architecture']);model.load_state_dict(ck['model']);model.to(device).eval()
    return model,float(ck['temperature']),ck

def predict(model,audio,temperature=1.,device='cpu'):
    """Entire external file, consecutive 4s windows, last window zero padded. No looping."""
    audio=np.asarray(audio,dtype='float32')
    if audio.ndim!=1 or len(audio)==0 or not np.isfinite(audio).all():raise ValueError('Invalid mono waveform')
    chunks=[];durations=[]
    for start in range(0,len(audio),64000):
        part=audio[start:start+64000];durations.append(len(part));chunks.append(np.pad(part,(0,64000-len(part))))
    logits=[]
    with torch.inference_mode():
        for start in range(0,len(chunks),8):logits.append(model(torch.tensor(np.stack(chunks[start:start+8]),device=device)).cpu())
    z=torch.cat(logits).numpy();pooled=np.average(z,axis=0,weights=durations)/temperature
    p=np.exp(pooled-pooled.max());p/=p.sum()
    return dict(label=CLASSES[int(p.argmax())],probabilities=p.tolist(),window_logits=z.tolist(),classes=CLASSES)
