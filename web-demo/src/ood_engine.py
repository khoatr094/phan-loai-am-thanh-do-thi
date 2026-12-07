"""Inference for the three selected multi-label models only."""
import hashlib,json,sys,threading,logging
from pathlib import Path
from functools import lru_cache
import librosa,numpy as np,pandas as pd,soundfile as sf,torch
from .beats_profile import PROFILE as BEATS_PROFILE
from .multi_cnn_runtime import PROFILES as MULTI_CNN_PROFILES
ROOT=Path(__file__).resolve().parents[1]
CLASSES=BEATS_PROFILE['classes']
VI=['Còi xe','Trẻ em vui chơi','Chó sủa','Tiếng súng','Búa khoan','Còi hú','Nhạc đường phố']
MULTILABEL_ACTIVE=True
SINGLE_CNN_PROFILES={}
CHECKPOINTS={'beats':ROOT/BEATS_PROFILE['checkpoint'],**{k:ROOT/v['checkpoint'] for k,v in MULTI_CNN_PROFILES.items()}}
LOCK=threading.RLock()
def legacy_extensions_enabled():return False
def sha_file(path):
    digest=hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda:stream.read(4*1024*1024),b''):digest.update(block)
    return digest.hexdigest()
def availability():
    return pd.DataFrame([{'model':name,'ready':path.is_file(),'status':'Sẵn sàng' if path.is_file() else 'Thiếu trọng số'} for name,path in CHECKPOINTS.items()])
def _load(name,device):
    if name in MULTI_CNN_PROFILES:
        from .multi_cnn_runtime import load
        return load(name,device)
    if name!='beats':raise ValueError('Chỉ hỗ trợ CNN4, ResCNN và BEATs.')
    from .beats_runtime import BEATsClassifier
    checkpoint=CHECKPOINTS['beats']
    if sha_file(checkpoint)!=BEATS_PROFILE['checkpoint_sha256']:raise ValueError('Sai mã băm trọng số BEATs.')
    payload=torch.load(checkpoint,map_location='cpu',weights_only=False)
    if payload.get('classes',CLASSES)!=CLASSES or payload['epoch']!=BEATS_PROFILE['best_epoch']:raise ValueError('Sai cấu hình trọng số.')
    if not np.array_equal(payload['thresholds'],BEATS_PROFILE['thresholds']):raise ValueError('Sai ngưỡng chọn nhãn.')
    model=BEATsClassifier(payload['backbone_cfg']);model.load_state_dict(payload['model'],strict=True)
    model=model.to(device).eval()
    from .beats_fast import enable_fast_attention
    enable_fast_attention(model)
    return model,None
def infer(name,clip,device='cpu',ast_recipe='pooler',normalize=True):
    if name in MULTI_CNN_PROFILES:
        from .multi_cnn_runtime import infer as predict
        return predict(name,clip,device,loaded_model)
    if name!='beats':raise ValueError('Mô hình không được hỗ trợ.')
    if device=='directml':device='cpu'
    model,_=loaded_model(name,device)
    with torch.inference_mode():
        embedding=model.embedding(torch.from_numpy(clip[None].copy()).to(device))
        logits=model.head(embedding)
    if not torch.isfinite(logits).all() or not torch.isfinite(embedding).all():raise ValueError('Mô hình trả NaN/Inf.')
    return logits.cpu().numpy(),embedding.cpu().numpy()
def analyze(audio,name='beats',method='optimal',device='cpu',window_seconds=4.,ast_recipe='pooler',normalize=True,probability_threshold=None,rejection_threshold=None,checkpoint=None,mixture=False,label_mode='Tự động'):
    if name in MULTI_CNN_PROFILES:
        from .multi_cnn_runtime import analyze as predict
        return predict(audio,name,device,checkpoint,sys.modules[__name__],label_mode)
    return analyze_beats(audio,name,device,checkpoint,label_mode,ood_warning=method=='ood_warning')
def mix_by_ratio(a,b,percent):
    from .app_audio_policy import mix
    return mix(a,b,percent)
def read_audio(path):
    if not path:
        raise ValueError('Hãy tải lên hoặc ghi âm một tệp.')
    info = sf.info(str(path))
    if info.frames <= 0 or info.duration > 900:
        raise ValueError('Âm thanh phải dài hơn 0 và tối đa 900 giây.')
    audio, sr = sf.read(str(path), dtype='float32', always_2d=True)
    audio = audio.mean(axis=1)
    if not np.isfinite(audio).all():
        raise ValueError('Audio chứa NaN/Inf.')
    if sr != 16000:
        audio = librosa.resample(audio, orig_sr=sr, target_sr=16000)
    return np.asarray(audio, dtype=np.float32)

def fit_clip(audio, length=64000):
    if len(audio) > length:
        start = (len(audio) - length) // 2
        return audio[start:start + length]
    return np.pad(audio, (0, length - len(audio)))

def probabilities(name, logits):
    logits = np.atleast_2d(logits)
    if name == 'beats' or name in MULTI_CNN_PROFILES:
        return 1 / (1 + np.exp(-np.clip(logits, -50, 50)))
    ex = np.exp(logits - logits.max(axis=1, keepdims=True))
    return ex / ex.sum(axis=1, keepdims=True)

@lru_cache(maxsize=3)
def loaded_model(name, device='cpu'):
    return _load(name, device)

@lru_cache(maxsize=256)
def _cached_clip_inference(name, samples, device, ast_recipe, normalize):
    clip = np.frombuffer(samples, dtype=np.float32).copy()
    return (infer(name, clip, device, ast_recipe) if normalize
            else infer(name, clip, device, ast_recipe, normalize=False))

@lru_cache(maxsize=3)
def warm_model(name, device='cpu'):
    """Prepare weights and kernels once, without creating prediction records."""
    with LOCK:
        _cached_clip_inference(name,np.zeros(64000,dtype=np.float32).tobytes(),device,'pooler',True)

def warm_beats():
    warm_model('beats')

def prepare_selected_models(models):
    for name in models or []:
        if name not in CHECKPOINTS:continue
        try:
            warm_model(name)
        except Exception:
            logging.getLogger(__name__).exception('Không thể nạp trước %s',name)

def prime_audio(audio,name,normalize,window_seconds,checkpoint):
    """Cache the same complete windows as analyze(), without writing predictions."""
    if name not in CHECKPOINTS or window_seconds not in (2.,4.) or not 0<len(audio)<=900*16000:return
    for start in range(0,len(audio),int(window_seconds*16000)):
        checkpoint()
        chunk=fit_clip(audio[start:start+int(window_seconds*16000)])
        with LOCK:
            checkpoint()
            _cached_clip_inference(name,chunk.tobytes(),'cpu','pooler',normalize)

def analyze_beats(audio,name,device,checkpoint,label_mode,ood_warning=False):
    from .beats_runtime import choose
    if name!='beats':raise ValueError('BEATs chỉ hỗ trợ BEATs foreground.')
    x=np.asarray(audio,dtype=np.float32)
    if x.ndim!=1 or not x.size or not np.isfinite(x).all() or len(x)>900*16000:
        raise ValueError('Audio phải mono hữu hạn, dài hơn 0 và tối đa 900 giây.')
    if device=='auto':device=automatic_device()
    if device=='directml':device='cpu'  # Old ONNX graph has a different architecture/classes.
    artifact=None
    if ood_warning:
        from . import ood_detector
        artifact=ood_detector.active()
        if artifact is None:raise ValueError('Chưa có bộ cảnh báo OOD được kiểm tra cho BEATs.')
    rows=[]
    for start in range(0,len(x),64000):
        if checkpoint:checkpoint()
        end=min(start+64000,len(x));clip=np.pad(x[start:end],(0,64000-(end-start)))
        with LOCK:
            if checkpoint:checkpoint()
            logits,embedding=_cached_clip_inference('beats',clip.tobytes(),device,'pooler',True)
        p=probabilities('beats',logits)[0];selected=choose(logits,BEATS_PROFILE['thresholds'],label_mode,max_labels=BEATS_PROFILE.get('max_labels',2))[0]
        labels=', '.join(VI[j] for j in np.flatnonzero(selected))
        row=dict(start_s=start/16000,end_s=end/16000,prediction=labels,unknown=False,known_candidates=labels,
                 known_confidence=float(p.max()),ood_score=float(1-p.max()),threshold=1.,model='beats',method='confidence',
                 ood_enabled=False,model_version=BEATS_PROFILE['name'],checkpoint_sha256=BEATS_PROFILE['checkpoint_sha256'],
                 train_mix_per_pair=500,label_mode=label_mode,window_seconds=4.,engine_recovered=False,
                 selected_labels=json.dumps([CLASSES[j] for j in np.flatnonzero(selected)]),
                 drilling_verification_applied=False,class_verification_applied=False)
        for j,c in enumerate(CLASSES):row.update({c:float(p[j]),'label_score_'+c:float(p[j]),'selected_'+c:bool(selected[j]),'logit_'+c:float(logits[0,j])})
        row.update(ood_warning_enabled=artifact is not None,ood_warning=False)
        if artifact is not None:
            value=float(ood_detector.score(embedding,artifact)[0]);threshold=float(artifact[0]['threshold'])
            row.update(ood_warning=value>=threshold,ood_warning_score=value,ood_warning_threshold=threshold,
                       ood_score=value,threshold=threshold,method='ood_warning',
                       ood_artifact_sha256=artifact[0]['artifact_sha256'])
        rows.append(row)
    return pd.DataFrame(rows)

def selected_beats(frame,label_mode='Tự động'):
    """One consistent file summary; detailed windows keep their own decisions."""
    from .beats_runtime import choose
    weights=(frame.end_s-frame.start_s).to_numpy()
    logits=np.average(frame[['logit_'+c for c in CLASSES]].to_numpy(),axis=0,weights=weights)
    return np.flatnonzero(choose(logits,BEATS_PROFILE['thresholds'],label_mode,max_labels=BEATS_PROFILE.get('max_labels',2))[0])

@lru_cache(maxsize=1)
def automatic_device():
    if torch.cuda.is_available():
        try:
            probe=torch.ones((8,8),device='cuda');(probe@probe).sum().item();return 'cuda'
        except RuntimeError:logging.getLogger(__name__).exception('CUDA không sẵn sàng; dùng CPU.')
    return 'cpu'
