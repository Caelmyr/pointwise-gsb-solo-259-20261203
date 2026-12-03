import sys
sys.path.insert(0,'/workspace/analysis_bridge')
sys.path.insert(0,'/tmp/ohm-wheels')
import numpy as np
from common import *
from fit import build_basis, mixed_sensitivity

for name in ['horizontal-original','vertical-original','bridge-center-50','bridge-center-515']:
    arc=load_archive(name); angle=arc.manifest['analog_mixer_actual_degrees']
    d=measured_field00(arc)
    ideal=mixed_drive(angle)
    print('='*12,name,angle)
    print(' measured mean drive (drive elec [0,4,8,12]):', np.round(d['mean_drive'][[0,4,8,12]],4))
    print(' ideal mixed drive                            :', np.round(ideal[[0,4,8,12]],4))
    # sign agreement
    md=d['mean_drive'][[0,4,8,12]]; idd=ideal[[0,4,8,12]]
    print(' ratio md/ideal:', np.round(md/idd,3))
    # reference current phasor stats
    print(' reference current mA:', np.round(d['reference_ma'],3))
