"""Checkpoint-pinned BEATs OOD warning; never reject or remove classifier labels."""
import hashlib,json
from functools import lru_cache
from pathlib import Path
import numpy as np
ROOT=Path(__file__).resolve().parents[1]
ACTIVE=ROOT/'models/ood'

def load(folder,profile):
    folder=Path(folder);c=json.loads((folder/'guard.json').read_text(encoding='utf-8'))
    if (c.get('version')!=2 or c.get('kind')!='linear' or c.get('app_policy')!='warning_only'
        or c.get('checkpoint_sha256')!=profile['checkpoint_sha256'] or c.get('classes')!=profile['classes']
        or not c.get('validation_passed') or not c.get('test_passed')
        or c.get('sample_rate')!=16000 or c.get('model_samples')!=64000):
        raise ValueError('Bộ cảnh báo OOD chưa đạt kiểm tra hoặc không khớp BEATs đang dùng.')
    p=folder/'guard.npz'
    if hashlib.sha256(p.read_bytes()).hexdigest()!=c['artifact_sha256']:raise ValueError('Sai checksum OOD BEATs.')
    with np.load(p,allow_pickle=False) as f:w={k:f[k].copy() for k in f.files}
    if any(w[k].shape!=(768,) for k in ['mean','scale','coefficient']) or w['intercept'].shape!=(1,):raise ValueError('Sai kích thước bộ dò OOD.')
    if any(not np.isfinite(v).all() for v in w.values()) or np.any(w['scale']<=0) or not np.isfinite(c['threshold']):raise ValueError('Bộ dò OOD chứa giá trị không hợp lệ.')
    return c,w

@lru_cache(maxsize=1)
def active():
    if not (ACTIVE/'guard.json').exists():return None
    from .beats_profile import PROFILE
    return load(ACTIVE,PROFILE)

def score(embedding,artifact):
    c,w=artifact;x=np.atleast_2d(embedding).astype('float64')
    if x.shape[1]!=768 or not np.isfinite(x).all():raise ValueError('Đặc trưng OOD không hợp lệ.')
    return ((x-w['mean'])/w['scale'])@w['coefficient']+w['intercept'][0]
