"""Automatic predictions only. Ground truth is used by scoring, never decoding."""
import itertools
import numpy as np
from sklearn.metrics import precision_recall_fscore_support,hamming_loss,jaccard_score,confusion_matrix,roc_auc_score,average_precision_score
CLASSES=['car_horn','children_playing','dog_bark','gun_shot','jackhammer','siren','street_music']

def decode_count(logits,count_logits):
    k=np.argmax(count_logits,axis=1)+1;order=np.argsort(-logits,axis=1,kind='stable')
    p=np.zeros_like(logits,dtype=int)
    for j in range(3):
        ids=np.flatnonzero(k>j);p[ids,order[ids,j]]=1
    return p

def classification(y,p):
    y=np.asarray(y,dtype=int);p=np.asarray(p,dtype=int)
    exact=np.all(y==p,1);true_count=y.sum(1);pred_count=p.sum(1)
    out=dict(n=len(y),exact=float(exact.mean()),count_accuracy=float((true_count==pred_count).mean()),
             joint_labels_and_count=float((exact&(true_count==pred_count)).mean()),
             hamming_loss=float(hamming_loss(y,p)),jaccard_samples=float(jaccard_score(y,p,average='samples',zero_division=0)),
             count_confusion_0_1_2_3=confusion_matrix(true_count,pred_count,labels=[0,1,2,3]).tolist())
    for average in ['micro','macro','samples']:
        pr,re,f1,_=precision_recall_fscore_support(y,p,average=average,zero_division=0)
        out.update({f'precision_{average}':float(pr),f'recall_{average}':float(re),f'f1_{average}':float(f1)})
    return out

def known_scores(y,p):
    out=classification(y,p);groups=[]
    for k in [1,2,3]:
        mask=y.sum(1)==k
        out[f'cardinality_{k}']=classification(y[mask],p[mask]) if mask.any() else None
    for k in [1,2,3]:
        for labels in itertools.combinations(range(7),k):
            mask=np.all(y==[int(j in labels) for j in range(7)],1)
            if mask.any():groups.append(dict(labels=[CLASSES[j] for j in labels],n=int(mask.sum()),**{key:value for key,value in classification(y[mask],p[mask]).items() if key in ['exact','count_accuracy']}))
    out['groups']=groups
    out['balanced_exact_1_2_3']=float(np.mean([out[f'cardinality_{k}']['exact'] for k in [1,2,3] if out[f'cardinality_{k}']]))
    out['balanced_count_accuracy_1_2_3']=float(np.mean([out[f'cardinality_{k}']['count_accuracy'] for k in [1,2,3] if out[f'cardinality_{k}']]))
    out['min_group_exact']=min(g['exact'] for g in groups)
    return out

def score_common(y,has_ood,p,ood_prediction=None,ood_score=None):
    """Separate raw known-label task from optional open-set rejection policy."""
    y=np.asarray(y,int);has_ood=np.asarray(has_ood,bool);p=np.asarray(p,int)
    assert y.shape==p.shape and y.shape[1]==7 and len(y)==len(has_ood)
    assert set(np.unique(y))<={0,1} and set(np.unique(p))<={0,1}
    known=~has_ood
    out=dict(known_only_auto=known_scores(y[known],p[known]),
             all_raw=classification(y,p),ood=None,
             warning_only_note='Raw labels are never filtered by true cardinality/type. OOD warnings do not erase labels; gated open-set score is a separate derived policy.')
    if ood_prediction is not None:
        o=np.asarray(ood_prediction,bool);assert o.shape==has_ood.shape
        gated=p.copy();gated[o]=0
        out['ood']=dict(unknown_n=int(has_ood.sum()),known_n=int(known.sum()),unknown_recall=float(o[has_ood].mean()),
            known_false_positive_rate=float(o[known].mean()),known_false_positive_count=int(o[known].sum()),
            binary_accuracy=float((o==has_ood).mean()),confusion_known_ood=confusion_matrix(has_ood,o,labels=[False,True]).tolist(),
            open_set_gated=classification(y,gated),strict_joint_accuracy=float((np.all(gated==y,1)&(o==has_ood)).mean()))
        if ood_score is not None:
            out['ood'].update(auroc=float(roc_auc_score(has_ood,ood_score)),aupr_ood=float(average_precision_score(has_ood,ood_score)))
    return out
