"""Kaggle train/validation only. Blind test inference and scoring are separate programs."""
import argparse,json,sys,math,random,time,hashlib,csv
from pathlib import Path
import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader,Subset
from common_multi_cnn import JointCNN,objective,CLASSES,FEATURES,sha
from common_multilabel_metrics import decode_count,known_scores
POLICY=dict(seed=42,epochs=40,patience=8,batch=32,lr=.001,weight_decay=.0001,clip=1.,warmup=2,draws_per_cardinality=10500,norm_train_samples=2048,amp=False)
def js(p,x):p.write_text(json.dumps(x,indent=2,ensure_ascii=False),encoding='utf-8')
def save(p,x):tmp=p.with_suffix('.tmp');torch.save(x,tmp);tmp.replace(p)
def order(rows,epoch,c):
    rng=np.random.default_rng(c['seed']+epoch);groups={}
    for i,r in enumerate(rows):groups.setdefault(tuple(r['labels']),[]).append(i)
    ids=[]
    for labels,group in sorted(groups.items()):
        n=c['draws_per_cardinality']//{1:7,2:21,3:35}[len(labels)]
        if len(labels)==1:
            sources={}
            for i in group:sources.setdefault(rows[i]['source_group'],[]).append(i)
            values=[sources[k] for k in sorted(sources)];selected=[]
            while len(selected)<n:
                for j in rng.permutation(len(values)):
                    selected.append(int(rng.choice(values[j])))
                    if len(selected)==n:break
            ids+=selected
        else:ids+=rng.choice(group,n,replace=n>len(group)).tolist()
    assert len(ids)==31500
    return rng.permutation(ids).tolist()
def evaluate(model,ds,batch,device):
    model.eval();ys=[];zs=[];qs=[];es=[]
    with torch.inference_mode():
        for x,y in DataLoader(ds,batch_size=batch,num_workers=0):
            z,q,e=model(x.to(device),return_embedding=True)
            assert torch.isfinite(z).all() and torch.isfinite(q).all() and torch.isfinite(e).all()
            ys.append(y.numpy());zs.append(z.cpu().numpy());qs.append(q.cpu().numpy());es.append(e.cpu().numpy())
    return tuple(np.concatenate(a) for a in [ys,zs,qs,es])
def metrics(y,z,q):return known_scores(y.astype(int),decode_count(z,q))
def rank(s):return (min(s[f'cardinality_{k}']['exact'] for k in [1,2,3]),s['balanced_exact_1_2_3'])
def norm(model,ds,rows,c,device):
    rng=np.random.default_rng(c['seed']);ids=[]
    for k in [1,2,3]:
        available=[i for i,r in enumerate(rows) if len(r['labels'])==k]
        ids+=rng.choice(available,c['norm_train_samples']//3,replace=False).tolist()
    sums=torch.zeros(64,device=device,dtype=torch.float64);squares=sums.clone();n=0
    with torch.inference_mode():
        for x,_ in DataLoader(Subset(ds,ids),batch_size=c['batch']):
            m=model.frontend(x.to(device)).double();sums+=m.sum((0,1,3));squares+=m.square().sum((0,1,3));n+=m.shape[0]*m.shape[3]
    mean=sums/n;std=(squares/n-mean.square()).clamp_min(1e-6).sqrt()
    model.mean.copy_(mean.float().reshape(1,1,64,1));model.std.copy_(std.float().reshape(1,1,64,1))

def fit_ood(model,out,datasets,plans,args,device):
    from sklearn.preprocessing import StandardScaler
    from sklearn.linear_model import LogisticRegression
    from sklearn.metrics import roc_auc_score
    from threadpoolctl import threadpool_limits
    import soundfile as sf
    assert (out/'complete.json').exists() and not (out/'test_opened.json').exists()
    ck=torch.load(out/'best.pt',map_location='cpu',weights_only=False);model.load_state_dict(ck['model']);model.eval()
    refs=json.loads((Path(args.ood)/'known_train_reference_ids.json').read_text());mapping={r['id']:i for i,r in enumerate(plans['train'])}
    assert len(refs)==len(set(refs))==5204 and all(i in mapping for i in refs)
    yt,_,_,et=evaluate(model,Subset(datasets['train'],[mapping[i] for i in refs]),64,device)
    with np.load(out/'validation_best.npz') as f:yv=f['y'];ev=f['embedding']
    manifest=json.loads((Path(args.ood)/'manifest.json').read_text());unknown={}
    for split in ['train','validation']:
        rows=[r for r in manifest if r['split']==split];emb=[]
        with torch.inference_mode():
            for start in range(0,len(rows),64):
                xx=[]
                for r in rows[start:start+64]:
                    p=Path(args.ood)/r['path'];assert sha(p)==r['sha256_wav'];x,sr=sf.read(p,dtype='float32');assert sr==16000 and x.shape==(64000,);xx.append(x)
                _,_,e=model(torch.from_numpy(np.stack(xx)).to(device),return_embedding=True);emb.append(e.cpu().numpy())
        unknown[split]=(rows,np.concatenate(emb))
    ur,ut=unknown['train'];_,uv=unknown['validation'];x=np.r_[et,ut].astype('float64');target=np.r_[np.zeros(len(et)),np.ones(len(ut))];weight=np.zeros(len(x))
    for k in [1,2,3]:
        ix=np.flatnonzero(yt.sum(1)==k);weight[ix]=1/(3*len(ix))
    cats=sorted({r['category'] for r in ur})
    for cat in cats:
        ix=np.array([i for i,r in enumerate(ur) if r['category']==cat]);weight[len(et)+ix]=1/(len(cats)*len(ix))
    weight*=len(x)/2;scaler=StandardScaler().fit(x,sample_weight=weight)
    with threadpool_limits(limits=4):detector=LogisticRegression(C=.1,max_iter=2000,random_state=42).fit(scaler.transform(x),target,sample_weight=weight)
    assert detector.n_iter_.max()<2000
    ks=detector.decision_function(scaler.transform(ev));us=detector.decision_function(scaler.transform(uv))
    def quantile(v,p):return float(np.nextafter(np.sort(v)[int(math.ceil(len(v)*p))-1],np.inf))
    threshold=quantile(ks,.99)
    for labels in np.unique(yv,axis=0):threshold=max(threshold,quantile(ks[np.all(yv==labels,1)],.95))
    minimum=min(float((ks[np.all(yv==r,1)]<threshold).mean()) for r in np.unique(yv,axis=0))
    passed=(ks<threshold).mean()>=.99 and minimum>=.95 and (us>=threshold).mean()>=.5
    np.savez_compressed(out/'ood_guard.npz',mean=scaler.mean_,scale=scaler.scale_,coefficient=detector.coef_[0],intercept=detector.intercept_)
    js(out/'ood_guard.json',dict(classes=CLASSES,checkpoint_sha256=sha(out/'best.pt'),artifact_sha256=sha(out/'ood_guard.npz'),threshold=threshold,validation_passed=bool(passed),known_retention=float((ks<threshold).mean()),minimum_group_retention=minimum,unknown_recall=float((us>=threshold).mean()),auroc=float(roc_auc_score(np.r_[np.zeros(len(ks)),np.ones(len(us))],np.r_[ks,us])),limits='Same20 OOD categories across development/test, pureOOD only; no known+unknown detection claim.'))

def main():
    p=argparse.ArgumentParser();p.add_argument('--root',required=True);p.add_argument('--out',required=True);p.add_argument('--architecture',choices=['cnn4','rescnn'],required=True)
    p.add_argument('--mode',choices=['prepare','smoke','train','fit-ood'],default='train');p.add_argument('--ood');p.add_argument('--hours',type=float,default=10.5);a=p.parse_args()
    root=Path(a.root).resolve();out=Path(a.out).resolve();out.mkdir(parents=True,exist_ok=True);sys.path.insert(0,str(root))
    import v11_runtime as runtime
    runtime.install(root);sources,cfg=runtime.core.read_sources(root);plans,sets=runtime.recipes(sources,10)
    c=dict(POLICY);sig=hashlib.sha256(json.dumps(dict(policy=c,architecture=a.architecture,data=cfg,code=sha(__file__),model=sha(Path(__file__).with_name('common_multi_cnn.py')),cnn=sha(Path(__file__).with_name('cnn_single_models.py'))),sort_keys=True).encode()).hexdigest()
    if (out/'pinned.json').exists():assert json.loads((out/'pinned.json').read_text())['signature']==sig
    else:js(out/'pinned.json',dict(signature=sig,policy=c,architecture=a.architecture,task='multilabel_auto_count',test_fold=10,from_scratch=True,selection='Minimum automatic Exact among1/2/3, tie average Exact. No known-count oracle.'))
    if a.mode=='prepare':
        js(out/'data_audit.json',dict(counts={s:len(r) for s,r in plans.items()},folds={s:sorted({r['fold'] for r in ss}) for s,ss in sets.items()},no_cross_split_source_overlap=True));return
    assert torch.cuda.is_available(),'Enable Kaggle GPU'
    assert not (out/'test_opened.json').exists(),'No fitting/training after shared test'
    torch.set_num_threads(4);random.seed(c['seed']);np.random.seed(c['seed']);torch.manual_seed(c['seed']);torch.cuda.manual_seed_all(c['seed'])
    torch.backends.cudnn.deterministic=True;torch.backends.cudnn.benchmark=False;device='cuda'
    model=JointCNN(a.architecture).to(device);datasets={s:runtime.Audio(root,sources,r) for s,r in plans.items() if s!='test'}
    if a.mode=='fit-ood':assert a.ood;fit_ood(model,out,datasets,plans,a,device);return
    if a.mode=='smoke':
        model.train();model.zero_grad(set_to_none=True);losses=[]
        for k in [1,2,3]:
            x,y=datasets['train'][next(i for i,r in enumerate(plans['train']) if len(r['labels'])==k)]
            z,q=model(x[None].to(device));loss,_,_=objective(z,q,y[None].to(device));assert torch.isfinite(loss);(loss/3).backward();losses.append(float(loss.detach()))
        n=float(nn.utils.clip_grad_norm_(model.parameters(),1.,error_if_nonfinite=True));assert any(p.grad is not None for p in model.count_head.parameters())
        js(out/'smoke.json',dict(passed=True,losses=losses,norm=n,not_a_training_result=True));return
    if (out/'complete.json').exists():print('Complete: fit OOD then run blind prediction separately');return
    opt=torch.optim.AdamW(model.parameters(),lr=c['lr'],weight_decay=c['weight_decay'])
    epoch=position=updates=stale=0;best=(-1.,-1.);history=[];total_loss=total_bce=total_ce=0.;samples=0;prior=0.;started=time.monotonic()
    if (out/'resume.pt').exists():
        ck=torch.load(out/'resume.pt',map_location='cpu',weights_only=False);assert ck['signature']==sig
        model.load_state_dict(ck['model']);opt.load_state_dict(ck['optimizer'])
        epoch=ck['epoch'];position=ck['position'];updates=ck['updates'];stale=ck['stale'];best=tuple(ck['best']);history=ck['history'];prior=ck['elapsed'];total_loss,total_bce,total_ce,samples=ck['loss_totals']
        random.setstate(ck['python_rng']);np.random.set_state(ck['numpy_rng']);torch.set_rng_state(ck['torch_rng']);torch.cuda.set_rng_state_all(ck['cuda_rng'])
    else:norm(model,datasets['train'],plans['train'],c,device)
    def resume():
        save(out/'resume.pt',dict(signature=sig,model=model.state_dict(),optimizer=opt.state_dict(),epoch=epoch,position=position,updates=updates,stale=stale,best=best,history=history,elapsed=prior+time.monotonic()-started,loss_totals=[total_loss,total_bce,total_ce,samples],python_rng=random.getstate(),numpy_rng=np.random.get_state(),torch_rng=torch.get_rng_state(),cuda_rng=torch.cuda.get_rng_state_all()))
    resume();steps=math.ceil(31500/c['batch']);warm=c['warmup']*steps;all_steps=c['epochs']*steps
    while epoch<c['epochs'] and stale<c['patience']:
        ids=order(plans['train'],epoch,c);model.train()
        while position<len(ids):
            batch=ids[position:position+c['batch']];x,y=next(iter(DataLoader(Subset(datasets['train'],batch),batch_size=len(batch),generator=torch.Generator().manual_seed(42))))
            opt.zero_grad(set_to_none=True);factor=(updates+1)/warm if updates<warm else .05+.95*.5*(1+math.cos(math.pi*min(1.,(updates-warm)/max(1,all_steps-warm))))
            for g in opt.param_groups:g['lr']=c['lr']*factor
            z,q=model(x.to(device),augment=True);loss,bce,ce=objective(z,q,y.to(device));assert torch.isfinite(loss);loss.backward();nn.utils.clip_grad_norm_(model.parameters(),c['clip'],error_if_nonfinite=True);opt.step()
            n=len(batch);position+=n;updates+=1;samples+=n;total_loss+=float(loss.detach())*n;total_bce+=float(bce.detach())*n;total_ce+=float(ce.detach())*n
            if updates%20==0:resume()
            if updates%100==0:print(a.architecture,'epoch',epoch+1,position,'/31500','loss',round(total_loss/samples,5),flush=True)
            if time.monotonic()-started>a.hours*3600:resume();print('SOFT STOP: save output and resume same folder/config',flush=True);return
        y,z,q,e=evaluate(model,datasets['validation'],64,device);s=metrics(y,z,q);r=rank(s)
        if r>best:
            best=r;stale=0;save(out/'best.pt',dict(signature=sig,model=model.state_dict(),architecture=a.architecture,classes=CLASSES,features=FEATURES,task='multilabel_auto_count',epoch=epoch+1,test_fold=10,policy=c,validation=s))
            np.savez_compressed(out/'validation_best.npz',y=y,logits=z,count_logits=q,embedding=e);js(out/'validation_metrics.json',s)
        else:stale+=1
        h=dict(epoch=epoch+1,train_loss=total_loss/samples,train_bce=total_bce/samples,train_count_ce=total_ce/samples,selection=r[0],balanced_exact=r[1],**{f'exact_auto_{k}':s[f'cardinality_{k}']['exact'] for k in [1,2,3]},**{f'count_accuracy_{k}':s[f'cardinality_{k}']['count_accuracy'] for k in [1,2,3]})
        history.append(h);js(out/'history.json',history)
        with (out/'history.csv').open('w',newline='',encoding='utf-8-sig') as f:w=csv.DictWriter(f,fieldnames=list(h));w.writeheader();w.writerows(history)
        print(h,flush=True);epoch+=1;position=0;total_loss=total_bce=total_ce=0.;samples=0;resume()
    ck=torch.load(out/'best.pt',map_location='cpu',weights_only=False);js(out/'complete.json',dict(signature=sig,epochs_completed=epoch,best_epoch=ck['epoch'],elapsed_seconds=prior+time.monotonic()-started,test_not_opened=True))
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig,axs=plt.subplots(1,2,figsize=(11,4))
    for key in ['train_loss','train_bce','train_count_ce']:axs[0].plot([r['epoch'] for r in history],[r[key] for r in history],label=key)
    for k in [1,2,3]:axs[1].plot([r['epoch'] for r in history],[r[f'exact_auto_{k}'] for r in history],label=f'Exact auto{k}')
    for ax in axs:ax.legend();ax.set_xlabel('Epoch')
    for ext in ['png','pdf','svg']:fig.savefig(out/f'learning_curves.{ext}',bbox_inches='tight')
    plt.close(fig)
if __name__=='__main__':main()
