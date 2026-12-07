"""Pinned V11-data multi-label CNN4/ResCNN; count predicted from waveform."""
import hashlib,json,sys
from pathlib import Path
from functools import lru_cache
import numpy as np
import pandas as pd
import torch
ROOT=Path(__file__).resolve().parents[1]
PROFILES={
 'cnn4':dict(checkpoint='models/cnn4/best.pt',sha='917f18e48077d5edbaec27957568429dc6661c4708a39938d29cc2d213ecbdf9'),
 'rescnn':dict(checkpoint='models/rescnn/best.pt',sha='03f7516be6bbd12345d7328ed86b3507dd5b6852944bfc908a60afc93b69b36d')}
def load(name,device):
 p=ROOT/PROFILES[name]['checkpoint']
 if hashlib.sha256(p.read_bytes()).hexdigest()!=PROFILES[name]['sha']:raise ValueError('Sai checkpoint CNN đa nhãn đã chốt.')
 from .joint_cnn import JointCNN,CLASSES
 ck=torch.load(p,map_location='cpu',weights_only=False)
 assert ck['task']=='multilabel_auto_count' and ck['architecture']==name and ck['classes']==CLASSES
 model=JointCNN(name);model.load_state_dict(ck['model'],strict=True)
 return model.to(device).eval(),None
def infer(name,clip,device,loader):
 model,_=loader(name,device)
 with torch.inference_mode():z,q=model(torch.from_numpy(np.asarray(clip,dtype='float32')[None].copy()).to(device))
 if not torch.isfinite(z).all() or not torch.isfinite(q).all():raise ValueError('CNN trả NaN/Inf.')
 return z.cpu().numpy(),q.cpu().numpy()
def selected(frame,classes,label_mode='Tự động'):
 w=(frame.end_s-frame.start_s).to_numpy();z=np.average(frame[['logit_'+c for c in classes]],axis=0,weights=w)
 q=np.average(frame[['count_logit_'+str(k) for k in [1,2,3]]],axis=0,weights=w)
 k=int(q.argmax())+1 if label_mode=='Tự động' else int(next(c for c in label_mode if c.isdigit()))
 return np.argsort(-z,kind='stable')[:k]
def analyze(audio,name,device,checkpoint,engine,label_mode):
 x=np.asarray(audio,dtype='float32')
 if x.ndim!=1 or not len(x) or not np.isfinite(x).all() or len(x)>900*16000:raise ValueError('Âm thanh phải mono, hữu hạn và tối đa900giây.')
 if device=='auto':device=engine.automatic_device()
 if device=='directml':device='cpu'
 rows=[]
 for start in range(0,len(x),64000):
  if checkpoint:checkpoint()
  end=min(start+64000,len(x));clip=np.pad(x[start:end],(0,64000-end+start))
  with engine.LOCK:z,q=engine._cached_clip_inference(name,clip.tobytes(),device,'pooler',True)
  prob=1/(1+np.exp(-np.clip(z[0],-50,50)))
  k=int(q[0].argmax())+1 if label_mode=='Tự động' else int(next(c for c in label_mode if c.isdigit()))
  ids=np.argsort(-z[0],kind='stable')[:k];labels=' · '.join(engine.VI[j] for j in ids)
  row=dict(start_s=start/16000,end_s=end/16000,prediction=labels,unknown=False,known_candidates=labels,known_confidence=float(prob.max()),ood_score=float(1-prob.max()),threshold=1.,model=name,method='auto_count_topk',ood_enabled=False,task='multilabel_auto_count',model_version=name.upper()+' đa nhãn',checkpoint_sha256=PROFILES[name]['sha'],label_mode=label_mode,window_seconds=4.,engine_recovered=False,selected_labels=json.dumps([engine.CLASSES[j] for j in ids]))
  for j,c in enumerate(engine.CLASSES):row.update({c:float(prob[j]),'label_score_'+c:float(prob[j]),'selected_'+c:j in ids,'logit_'+c:float(z[0,j])})
  for j in range(3):row['count_logit_'+str(j+1)]=float(q[0,j])
  rows.append(row)
 return pd.DataFrame(rows)
