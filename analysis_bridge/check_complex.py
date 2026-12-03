import sys
sys.path.insert(0,'/workspace/analysis_bridge')
sys.path.insert(0,'/tmp/ohm-wheels')
import numpy as np
from common import *
from fit import archive_fit

# complex WLS: real block has full design; imag block zero design (real FEM), same sigma
for name in ['horizontal-original','vertical-original','bridge-center-50','bridge-center-515']:
    r=archive_fit(name, True)
    D=r['design']; sig=r['sigma']; delta=r['delta']
    Xc=np.vstack([D, np.zeros_like(D)])
    yc=np.r_[delta.real, delta.imag]
    wc=np.r_[sig, sig]
    Aw=Xc/wc[:,None]
    info=Aw.T@(Xc/wc[:,None])
    cov=np.linalg.inv(info)
    est=cov@(Aw.T@(yc/wc))
    se=np.sqrt(np.diag(cov))
    print(f"{name:24s} real-fit dgh={r['estimate'][0]:+.5f} dgv={r['estimate'][1]:+.5f} SE={np.round(r['se'],6)} | "
          f"complex-stack dgh={est[0]:+.5f} dgv={est[1]:+.5f} SE={np.round(se,6)}")
    print('   imag residual ohm:', np.round(delta.imag,5))
