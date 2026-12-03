import sys
sys.path.insert(0,'/tmp/ohm-wheels')
import json, numpy as np
a=json.load(open('/workspace/analysis_bridge/evidence/joint_fit.json'))
scan=np.load('/workspace/analysis_bridge/evidence/angle_scan_0p01deg.npy')
print('fit rows',len(a),'scan shape',scan.shape,'angles span',scan[0,0],scan[-1,0])
s=json.load(open('/workspace/analysis_bridge/evidence/shunt_horizontal-partition-return.json'))
print('pair rows',len(s['pairs']),'keys',list(s['pairs'][0].keys()))
print('fraction',round(s['in_phase_fraction'],5),'accepted',s['accepted'])
s2=json.load(open('/workspace/analysis_bridge/evidence/shunt_vertical-partition-return.json'))
print('vertical fraction',round(s2['in_phase_fraction'],5),'accepted',s2['accepted'])
