from pathlib import Path
import numpy as np
from tinygrad import Tensor
from tinygrad.helpers import BEAM
from catalan_dggs_gpu import Stencil, HexConv, HexDepthwiseConv
import catalan_dggs_gpu.benchmark as bm
from catalan_dggs_gpu.conv import _HexOperator
original=_HexOperator.compiled
records=[]
def spy(self,strategy=None):
 runner=original(self,strategy)
 record={'strategy':runner.strategy,'creation_beam':BEAM.value,'call_beams':[]};records.append(record)
 class Wrapper:
  def __getattr__(self,key): return getattr(runner,key)
  def __setattr__(self,key,value): return setattr(runner,key,value)
  def __call__(self,x): record['call_beams'].append(BEAM.value);return runner(x)
 return Wrapper()
_HexOperator.compiled=spy
report=bm.run_case(Path('target/debug/mbd.exe'),level=0,channels=3,out_channels=5,iterations=1,beam=0)
print('benchmark traced runner identities:',records)
print('oracle passed:',report['oracle']['all_passed'])
_HexOperator.compiled=original
s=Stencil.from_native('target/debug/mbd.exe',0)
for cls in [HexConv,HexDepthwiseConv]:
 layer=cls(s,1,1,mode='directional',bias=False) if cls is HexConv else cls(s,1,mode='directional',bias=False)
 w=np.ones(layer.weight.shape,dtype=np.float32);w[6]=np.nan
 layer.weight.assign(Tensor(w,device='CUDA')).realize()
 y=layer(Tensor.ones(1,12,1,device='CUDA')).numpy()
 print('nonfinite padded weight',cls.__name__,y.reshape(-1).tolist())

