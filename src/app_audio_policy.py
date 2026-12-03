"""Chỉ dùng chính sách âm gốc, không lặp để kéo dài sự kiện."""
import numpy as np
from .beats_runtime import mix_sources
POLICY='original'
TITLE='Không lặp'
def single(audio):
    return np.asarray(audio,dtype=np.float32)
def mix(a,b,percent):
    return mix_sources(a,b,percent)
