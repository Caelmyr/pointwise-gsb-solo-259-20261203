import sys
sys.path.insert(0,'/workspace/analysis_bridge')
sys.path.insert(0,'/tmp/ohm-wheels')
import numpy as np
from common import *
from fit import archive_fit, pickup_noise_std, build_basis, mixed_sensitivity, wls_fit, SE_THRESHOLD_S

# ideal mix with sign flipped to match measured polarity
for name in ['horizontal-original','vertical-original','bridge-center-50','bridge-center-515']:
    arc=load_archive(name); model=BridgeModel(arc); pairs=field00_pairs(arc)
    h,std,_=pickup_noise_std(); sigma=std/np.sqrt(12)
    angle=arc.manifest['analog_mixer_actual_degrees']
    ba,bb=build_basis(model,pairs)
    sh,sv=mixed_sensitivity(ba,bb,angle); sh,sv=-sh,-sv
    z_meas,_,_=measured_transfers(arc)
    z_base=model.transfers(-mixed_drive(angle),pairs)
    r=wls_fit(z_meas-z_base, sh, sv, sigma)
    rm=archive_fit(name, True)
    print(f"{name:24s} flipped-ideal dgh={r['estimate'][0]:+.5f} dgv={r['estimate'][1]:+.5f} | "
          f"meas-drive dgh={rm['estimate'][0]:+.5f} dgv={rm['estimate'][1]:+.5f} | "
          f"SE {r['se'][0]:.5f},{r['se'][1]:.5f}")

# information design: condition number of normalized information matrix at gate angles
scan=np.load('/workspace/analysis_bridge/angle_scan.npy')
print('\nAt scan endpoints design independence (rank values):', set(scan[:,3]))
arc=load_archive('horizontal-original'); model=BridgeModel(arc); pairs=field00_pairs(arc)
ba,bb=build_basis(model,pairs); h,std,_=pickup_noise_std(); sigma=std/np.sqrt(12)
for ang in [0.0,12.4921,45.0,87.4412,90.0]:
    sh,sv=mixed_sensitivity(ba,bb,ang)
    D=np.column_stack((sh.real,sv.real))/sigma[:,None]
    info=D.T@D
    cond=np.linalg.cond(info)
    corr=info[0,1]/np.sqrt(info[0,0]*info[1,1])
    se=np.sqrt(np.diag(np.linalg.inv(info)))
    print(f' angle={ang:7.3f} cond(info)={cond:9.2f} col-corr={corr:+.4f} SE=({se[0]:.5f},{se[1]:.5f})')
