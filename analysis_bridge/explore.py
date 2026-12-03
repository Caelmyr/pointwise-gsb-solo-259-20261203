import sys, json, glob, os
sys.path.insert(0,'/tmp/ohm-wheels')
import numpy as np

ROOT='/tmp/inputs-inspect'
def load(name):
    d=f'{ROOT}/{name}'
    manifest=json.load(open(f'{d}/observation.json'))
    arrays={os.path.basename(f)[:-4]:np.load(f) for f in glob.glob(f'{d}/original/*.npy')}
    return manifest,arrays

for name in ['horizontal-original','vertical-original','bridge-center-50','bridge-center-515',
             'horizontal-partition-return','vertical-partition-return','horizontal-unwitnessed']:
    m,a=load(name)
    print('='*15,name,'angle',m['analog_mixer_actual_degrees'])
    for k in ['voltage_iq','current_iq','voltage_support','current_support','clocks_s','contact_iq',
              'contact_sigma','contact_support','branch_shunt_iq','branch_support','vertices_mm','triangles','boundary_edges']:
        print(f'  {k:18s}',a[k].shape,a[k].dtype)
    break
