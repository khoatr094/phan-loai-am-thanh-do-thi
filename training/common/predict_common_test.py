"""Blind inference: reads inputs.csv and WAVs only, never answers/provenance."""
import argparse,csv,json,hashlib,sys
from pathlib import Path
import numpy as np
import soundfile as sf
import torch
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from common_multilabel_metrics import decode_count
def digest(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def main():
    p=argparse.ArgumentParser();p.add_argument('--input',required=True);p.add_argument('--model',choices=['beats_v11','cnn4','rescnn','multilabel_cnn'],required=True)
    p.add_argument('--checkpoint');p.add_argument('--out',required=True);p.add_argument('--batch',type=int,default=16);p.add_argument('--verified-cache');a=p.parse_args()
    folder=Path(a.input);out=Path(a.out);out.parent.mkdir(parents=True,exist_ok=True)
    with (folder/'inputs.csv').open(encoding='utf-8-sig') as f:rows=list(csv.DictReader(f))
    assert set(rows[0])=={'sample_id','path','sha256_wav','sample_rate','samples'},'Inference manifest contains unexpected fields'
    torch.set_num_threads(4);device='cuda' if torch.cuda.is_available() else 'cpu'
    if a.verified_cache:
        assert a.model=='beats_v11'
        with np.load(a.verified_cache,allow_pickle=False) as f:
            assert list(f['sample_id'])==[r['sample_id'] for r in rows] and list(f['sha256_wav'])==[r['sha256_wav'] for r in rows]
            cached={k:f[k].copy() for k in f.files}
        expected='54cc4a594253b8b68ccb95d2f0c7c67b180abc639fa371b8ea0dd66fb1bdda81'
        assert str(cached['checkpoint_sha256'])==expected
        model=None;cksha=expected;task='multilabel_1_2_3';guard=None
    else:
        cached=None
        if a.model=='multilabel_cnn':
            from common_multi_cnn import JointCNN,load_guard
            ck=torch.load(a.checkpoint,map_location='cpu',weights_only=False)
            assert ck['task']=='multilabel_auto_count' and ck['test_fold']==10
            model=JointCNN(ck['architecture']);model.load_state_dict(ck['model']);model.to(device).eval()
            guard=load_guard(Path(a.checkpoint).parent,cksha=digest(a.checkpoint));cksha=digest(a.checkpoint);task=ck['task']
            lock=Path(a.checkpoint).parent/'test_opened.json'
            locked=dict(checkpoint_sha256=cksha,input_manifest_sha256=digest(folder/'inputs.csv'),policy='automatic count + top-k; no ground truth input')
            if lock.exists():assert json.loads(lock.read_text())==locked
            else:lock.write_text(json.dumps(locked,indent=2),encoding='utf-8')
        else:
            from src import ood_engine as engine
            name='beats' if a.model=='beats_v11' else a.model
            model,_=engine.loaded_model(name,device);cksha=engine.sha_file(engine.CHECKPOINTS[name]);task='multilabel_1_2_3' if name=='beats' else 'single_label_native_baseline'
            if name=='beats':
                from src import v11_ood
                guard=v11_ood.active()
            else:guard=None
    def load(r):
        path=folder/r['path'];assert digest(path)==r['sha256_wav']
        x,sr=sf.read(path,dtype='float32');assert sr==16000 and x.shape==(64000,) and np.isfinite(x).all()
        return x
    with out.open('w',encoding='utf-8') as f,torch.inference_mode():
        for start in range(0,len(rows),a.batch):
            rr=rows[start:start+a.batch]
            if cached is not None:
                for r in rr:load(r)
                z=cached['logits'][start:start+len(rr)];ood=cached['ood_score'][start:start+len(rr)];threshold=float(cached['ood_threshold'])
                from src.v9_runtime import choose
                pred=choose(z,[.3,.375,.425,.4,.4,.875,.325],max_labels=3)
            else:
                x=torch.from_numpy(np.stack([load(r) for r in rr])).to(device)
                if a.model=='beats_v11':
                    e=model.embedding(x);z=model.head(e).cpu().numpy()
                    from src.v9_runtime import choose
                    pred=choose(z,engine.BEATS_PROFILE['thresholds'],max_labels=3)
                    if guard is not None:ood=v11_ood.score(e.cpu().numpy(),guard);threshold=guard[0]['threshold']
                    else:ood=None
                elif a.model=='multilabel_cnn':
                    z,q,e=model(x,return_embedding=True);pred=decode_count(z.cpu().numpy(),q.cpu().numpy())
                    if guard is not None:
                        from common_multi_cnn import guard_score
                        ood=guard_score(e.cpu().numpy(),guard);threshold=guard[0]['threshold']
                    else:ood=None
                else:
                    z=model(x).cpu().numpy();pred=np.zeros_like(z,dtype=int);pred[np.arange(len(z)),np.argmax(z,1)]=1;ood=None
            for i,r in enumerate(rr):
                labels=np.flatnonzero(pred[i]).tolist()
                f.write(json.dumps(dict(sample_id=r['sample_id'],sha256_wav=r['sha256_wav'],labels=labels,predicted_count=len(labels),ood_flag=bool(ood[i]>=threshold) if ood is not None else None,ood_score=float(ood[i]) if ood is not None else None,checkpoint_sha256=cksha,task=task,inference_source='verified_frozen_same_input_cache' if cached is not None else 'waveform_inference'))+'\n')
            if (start//a.batch)%20==0:print('PREDICT',a.model,min(start+a.batch,len(rows)),'/',len(rows),flush=True)
    (out.parent/(out.stem+'_LOCK.json')).write_text(json.dumps(dict(model=a.model,checkpoint_sha256=cksha,input_manifest_sha256=digest(folder/'inputs.csv'),predictions_sha256=digest(out),answers_read=False,labels_or_count_provided=False,task=task),indent=2),encoding='utf-8')
if __name__=='__main__':main()
