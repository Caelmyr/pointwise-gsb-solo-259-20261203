import sys
sys.path.insert(0,'/workspace/analysis_bridge')
sys.path.insert(0,'/tmp/ohm-wheels')
import numpy as np
from common import *

# unwitnessed: field-00 has no supported branch code
arc=load_archive('horizontal-unwitnessed')
sup=arc.arrays['branch_support'][0]
print('unwitnessed branch support by shot:', sup.sum(axis=1))
print('field-00 supported branch pairs:', int(sup[0].sum()))
# its clock file exists but pairs are unsupported at field-00
clk=np.load(f'{INPUT_DIR}/horizontal-unwitnessed-shunt-clock.npy')
print('unwitnessed shunt-clock identical to horizontal-original:',
      np.array_equal(clk, np.load(f'{INPUT_DIR}/horizontal-original-shunt-clock.npy')))

# original archives' own shunt evidence (same-recorder witness)
for name in ['horizontal-original','vertical-original','bridge-center-50','bridge-center-515']:
    a=load_archive(name)
    s=a.arrays['branch_support'][0,0]
    ext_clock=np.load(f'{INPUT_DIR}/{name}-shunt-clock.npy')[0,0]
    cur_clock=a.arrays['clocks_s'][0,0][:,1]
    dt=ext_clock-cur_clock
    print(f'{name:24s} field00 branch pairs={int(s.sum())} max|dt|={np.abs(dt).max():.2e}')
