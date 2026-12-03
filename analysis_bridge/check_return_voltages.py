import sys
sys.path.insert(0,'/workspace/analysis_bridge')
sys.path.insert(0,'/tmp/ohm-wheels')
import numpy as np
from common import *
from fit import archive_fit, pickup_noise_std
from scipy.sparse.linalg import splu

for orig,ret in [('horizontal-original','horizontal-partition-return'),
                 ('vertical-original','vertical-partition-return')]:
    ao=load_archive(orig); ar=load_archive(ret)
    model=BridgeModel(ar)
    r=archive_fit(orig, True)
    gamma=model.gamma0.copy(); gamma[model.hmask]+=r['estimate'][0]; gamma[model.vmask]+=r['estimate'][1]
    fac=splu(model.matrix(gamma))
    d=measured_field00(ar)
    pairs=field00_pairs(ar)
    z_ret,_,_=measured_transfers(ar)
    t=fac.solve(np.r_[np.zeros(model.n), d['mean_drive'], [0]])[model.n:model.n+model.e]
    z_pred=np.array([t[a]-t[b] for a,b in pairs])
    _,std,_=pickup_noise_std(); sig=std/np.sqrt(12)
    resid=(z_ret-z_pred).real
    print('='*12,ret)
    print(' return angle', ar.manifest['analog_mixer_actual_degrees'], 'original angle', ao.manifest['analog_mixer_actual_degrees'])
    print(' standardized resid:', np.round(resid/sig,2))
    print(' rms/sigma mean:', round(float(np.sqrt((resid**2).mean())/sig.mean()),3), ' max abs std:', round(float(np.max(np.abs(resid/sig))),3))
    # original vs return measured transfers: same sheet different visit noise
    z_o,_,_=measured_transfers(ao)
    print(' original-vs-return transfer rms ohm:', round(float(np.sqrt(((z_o-z_ret).real**2).mean())),6))
