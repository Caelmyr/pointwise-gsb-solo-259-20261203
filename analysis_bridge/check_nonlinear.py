import sys
sys.path.insert(0,'/workspace/analysis_bridge')
sys.path.insert(0,'/tmp/ohm-wheels')
import numpy as np
from common import *
from fit import archive_fit, pickup_noise_std

for name in ['horizontal-original','vertical-original','bridge-center-50','bridge-center-515']:
    arc=load_archive(name)
    model=BridgeModel(arc)
    pairs=field00_pairs(arc)
    r=archive_fit(name, use_measured_drive=True)
    dgh,dgv=r['estimate']
    drive=r.get('drive')
    from common import measured_field00
    drive=measured_field00(arc)['mean_drive']
    gamma=model.gamma0.copy()
    gamma[model.hmask]+=dgh
    gamma[model.vmask]+=dgv
    z_nl=model.transfers(drive,pairs, ) if False else None
    # rebuild matrix with modified gamma (new factor)
    from scipy.sparse.linalg import splu
    fac=splu(model.matrix(gamma))
    def term(drv):
        rhs=np.zeros(model.n+model.e+1,dtype=complex)
        rhs[model.n:model.n+model.e]=drv
        return fac.solve(rhs)[model.n:model.n+model.e]
    t=term(drive)
    z_nl=np.array([t[a]-t[b] for a,b in pairs])
    lin_pred=r['z_base']+r['design']@r['estimate']
    print('='*12,name)
    print(' dgh,dgv =',np.round(r['estimate'],5))
    print(' meas - nl residual ohm:', np.round((r['z_meas']-z_nl).real,6))
    print(' rms meas-nl:', round(float(np.sqrt(np.mean((r['z_meas']-z_nl).real**2))),6),
          ' rms lin-nl:', round(float(np.sqrt(np.mean((lin_pred-z_nl).real**2))),6),
          ' noise sigma mean:', round(float(r['sigma'].mean()),6))
    # held sources forward check later
