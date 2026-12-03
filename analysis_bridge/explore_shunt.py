import sys, glob, os
sys.path.insert(0,'/workspace/analysis_bridge')
sys.path.insert(0,'/tmp/ohm-wheels')
import numpy as np
from common import *

pairs_info={
 'horizontal-original':('horizontal-partition-return','horizontal-original-shunt-clock.npy','horizontal-partition-return-shunt-clock.npy'),
 'vertical-original':('vertical-partition-return','vertical-original-shunt-clock.npy','vertical-partition-return-shunt-clock.npy'),
}
for orig,(ret,oclk,rclk) in pairs_info.items():
    arc_o=load_archive(orig); arc_r=load_archive(ret)
    print('='*16,orig,'->',ret)
    print(' angle equal:', arc_o.manifest['analog_mixer_actual_degrees'], arc_r.manifest['analog_mixer_actual_degrees'])
    print(' recorder ids:', arc_o.recorder.id, arc_r.recorder.id, 'shunt ohm', arc_r.recorder.shunt_ohms)
    clocks_o=np.load(f'{INPUT_DIR}/{oclk}')
    clocks_r=np.load(f'{INPUT_DIR}/{rclk}')
    cur_clk=arc_r.arrays['clocks_s']  # (1,8,12,2)
    d=clocks_r[0]-cur_clk[0,:,:,1]
    print(' return ext-clock minus current clock: max|dt|=%.2e s, min=%.2e'%(np.abs(d).max(), d.min()))
    d0=clocks_o[0]-arc_o.arrays['clocks_s'][0,:,:,1]
    print(' ORIGINAL ext-clock minus original current clock max|dt|=%.2e'%np.abs(d0).max())
    # branch codes
    bs=arc_r.arrays['branch_shunt_iq']  # (1,8,12,2)
    sup=arc_r.arrays['branch_support'][0]
    print(' branch support shape',sup.shape,'all true?',sup.all())
    v=iq(bs)*arc_r.recorder.voltage_mv_per_adu  # mV
    i_ext=v/arc_r.recorder.shunt_ohms  # mA
    print(' |ext current| mA field-00 reps:', np.round(np.abs(i_ext[0,0]),4))
    print(' ext current sample complex:', np.round(complex_parts(i_ext[0,0,0]),5).tolist())
