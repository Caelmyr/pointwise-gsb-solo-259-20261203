import sys, json, glob, os, math, csv
sys.path.insert(0,'/tmp/ohm-wheels')
import numpy as np

ROOT='/tmp/inputs-inspect'
def load(name):
    d=f'{ROOT}/{name}'
    manifest=json.load(open(f'{d}/observation.json'))
    arrays={os.path.basename(f)[:-4]:np.load(f) for f in glob.glob(f'{d}/original/*.npy')}
    return manifest,arrays
def iq(x): return x[...,0]+1j*x[...,1]

# noise csv
rows=[]
with open('/workspace/data/boundary-bridge-inputs/拾取原噪声.csv', encoding='utf-8-sig') as f:
    r=csv.reader(f); header=next(r)
    for row in r: rows.append([float(x) for x in row[1:]])
noise=np.array(rows)
print('noise shape', noise.shape, 'header', header)
print('mean', np.round(noise.mean(axis=0),7))
print('std ddof1', np.round(noise.std(axis=0,ddof=1),7))
print('std/ sqrt12', np.round(noise.std(axis=0,ddof=1)/math.sqrt(12),7))

# measured field-00 transfers per archive
for name in ['horizontal-original','vertical-original','bridge-center-50','bridge-center-515']:
    m,a=load(name)
    rec=m['recorder']; f=593.0
    v=iq(a['voltage_iq'])*rec['voltage_mv_per_adu']
    cur=iq(a['current_iq'])*rec['current_ma_per_adu']
    clk=a['clocks_s'][0,0]
    vrot=v[0,0]*np.exp(-2j*np.pi*f*(clk[:,0]-clk[:,1]))[:,None]
    # reference current: distributed -> supplied electrode with largest median magnitude among drive [0,4,8,12]
    born=cur[0,0][:,[0,4,8,12]]
    comp=born-born.sum(axis=1,keepdims=True)/4
    sup=[0,4,8,12][np.argmax(np.median(np.abs(born),axis=0))]
    ref=cur[0,0][:,sup]  # injected phasor per rep
    pairs=m['sources'][0]['receive_pairs']
    z=[]
    for p in pairs:
        vv=vrot[:,p[0]]-vrot[:,p[1]]
        z.append((vv/ref).mean())
    z=np.array(z)
    # per-pair repeat std
    zs=[]
    for p in pairs:
        vv=vrot[:,p[0]]-vrot[:,p[1]]
        zs.append(vv/ref)
    zs=np.array(zs)
    print('='*10,name,'angle',m['analog_mixer_actual_degrees'])
    print(' mean |z| ohm:', np.round(np.abs(z),4))
    print(' rep std ohm:', np.round(zs.std(axis=1,ddof=1),6))
    print(' mean z real:', np.round(z.real,4))
