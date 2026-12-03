"""Trộn âm theo đúng công thức của báo cáo. Đầu vào mono 16 kHz, 64.000 mẫu.
mix_pair(a,b,recipe): hai nguồn và một hàng bảng kê gốc.
mix_triple(single,pair): một âm đơn và một âm đôi gốc.
"""
import numpy as np

def mix_pair(a,b,recipe):
 """Recreate an archived pair; gains already include common peak reduction."""
 result=np.zeros(64000,dtype=np.float64)
 for x,side in [(a,'a'),(b,'b')]:
  offset=round(float(recipe[f'offset_{side}_giay'])*16000)
  n=int(recipe[f'so_mau_nguon_{side}'])
  buffer=np.zeros(64000,dtype=np.float64);buffer[offset:offset+n]=x[:n]
  result+=float(recipe[f'gain_{side}'])*buffer
 return result.astype('float32')

def active_rms(x):
 energy=np.mean(np.asarray(x,dtype='float64').reshape(-1,320)**2,axis=1)
 active=energy>=max(1e-6,float(energy.max())*.001)
 return float(np.sqrt(energy[active].mean())) if active.any() else 0.

def normalize(x):
 rms=active_rms(x)
 if rms<=0:raise ValueError('Silent component')
 return x*(.1/rms)

def mix_triple(single,pair):
 x=.5*normalize(single)+.5*normalize(pair)
 return (x*min(1.,10**(-1/20)/max(1e-12,float(np.max(np.abs(x)))))).astype('float32')
