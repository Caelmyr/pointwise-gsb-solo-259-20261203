import sys, json, glob, os
sys.path.insert(0,'/tmp/ohm-wheels')
import numpy as np

ROOT='/tmp/inputs-inspect'
def load(name):
    d=f'{ROOT}/{name}'
    manifest=json.load(open(f'{d}/observation.json'))
    arrays={os.path.basename(f)[:-4]:np.load(f) for f in glob.glob(f'{d}/original/*.npy')}
    return manifest,arrays

m,a=load('horizontal-original')
print('clocks field-00 (V,I):')
print(a['clocks_s'][0,0])
print('current support field-00:')
print(a['current_support'][0,0])
print('voltage support field-00 sum over reps:')
print(a['voltage_support'][0,0].sum(axis=0))
print('branch support by shot/reps:')
print(a['branch_support'][0].astype(int))
print('field00 drive contacts', m['sources'][0]['drive_contacts'], m['sources'][0]['drive_kind'])

# shunt clocks external
for n in ['horizontal-original-shunt-clock.npy','horizontal-partition-return-shunt-clock.npy','bridge-center-50-shunt-clock.npy','bridge-center-515-shunt-clock.npy','vertical-original-shunt-clock.npy','vertical-partition-return-shunt-clock.npy','horizontal-unwitnessed-shunt-clock.npy']:
    c=np.load(f'/workspace/data/boundary-bridge-inputs/{n}')
    print(n, c.shape, c.dtype)
    print(c)
