import sys, json, glob, os, math
sys.path.insert(0,'/tmp/ohm-wheels')
import numpy as np

ROOT='/tmp/inputs-inspect'
def load(name):
    d=f'{ROOT}/{name}'
    manifest=json.load(open(f'{d}/observation.json'))
    arrays={os.path.basename(f)[:-4]:np.load(f) for f in glob.glob(f'{d}/original/*.npy')}
    return manifest,arrays

def iq(x):
    return x[...,0]+1j*x[...,1]

for name in ['horizontal-original','vertical-original','bridge-center-50']:
    m,a=load(name)
    ang=math.radians(m['analog_mixer_actual_degrees'])
    cur=iq(a['current_iq'])*m['recorder']['current_ma_per_adu']  # (1,8,12,16)
    # mean over reps for field-00..03
    means=cur[0].mean(axis=1)
    print('='*12,name,'angle',m['analog_mixer_actual_degrees'])
    for s in range(4):
        print(' field-%0d'%s, m['sources'][s]['drive_kind'], m['sources'][s]['drive_contacts'],
              'nonzero elec:', np.flatnonzero(np.abs(means[s])>1e-4))
        print('   ', np.round(means[s],4))
    # check mixing: normalized pattern of field00 vs cos*f01+sin*f02
    n0=means[0]/np.abs(means[0]).max()
    mix=math.cos(ang)*means[1]+math.sin(ang)*means[2]
    nm=mix/np.abs(mix).max()
    print(' field00 normalized:', np.round(n0,3))
    print(' cos*f01+sin*f02   :', np.round(nm,3))
    print(' max abs diff:', np.abs(n0-nm).max())
    # check f03
