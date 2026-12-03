import sys
sys.path.insert(0,'/workspace/analysis_bridge')
sys.path.insert(0,'/tmp/ohm-wheels')
import numpy as np
from common import *

for name in ['horizontal-original','vertical-original','bridge-center-50','bridge-center-515']:
    arc = load_archive(name)
    model = BridgeModel(arc)
    angle = arc.manifest['analog_mixer_actual_degrees']
    pairs = field00_pairs(arc)
    z_meas, stack, _ = measured_transfers(arc)
    drive = mixed_drive(angle)
    z_base = model.transfers(drive, pairs)  # ohm for unit current
    sh, sv = model.strip_sensitivity(drive, pairs)
    node = model.solve_nodes(drive)
    dv = model.bridge_voltage(node)
    print('='*14, name, 'angle', angle)
    print(' bridge nodes', model.bridge_nodes, 'coords', model.chamber.vertices[list(model.bridge_nodes)])
    print(' bridge dV (mV per mA unit):', np.round(complex_parts(dv),5).tolist(), 'I_bridge mA equiv:', np.round(complex_parts(BRIDGE_G_S*dv),5).tolist())
    print(' meas real   :', np.round(z_meas.real,4))
    print(' base real   :', np.round(z_base.real,4))
    print(' delta real  :', np.round((z_meas-z_base).real,4))
    print(' |imag meas| :', np.round(np.abs(z_meas.imag),5))
    print(' h sens real :', np.round(sh.real,4))
    print(' v sens real :', np.round(sv.real,4))
