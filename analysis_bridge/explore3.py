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
    print('='*12,name)
    print(' manifest extra keys:', sorted(set(m.keys())-{'analog_mixer_actual_degrees','bands','certified_blank','datum','electrodes','format','kind','origin','recorder','repetitions','sha256_by_member','sheet_role','sources'}))
    print(' branch_support field-00:', a['branch_support'][0,0].astype(int))
    print(' branch_support all-shot sums:', a['branch_support'][0].sum(axis=1))
    print(' contact_support:', a['contact_support'][0].astype(int))
    print(' contact_iq[0,:4]:', a['contact_iq'][0,:4])
    print(' contact_sigma:', a['contact_sigma'][0])

m,a=load('horizontal-original')
# geometry: nearest nodes to (0.04,0.06) and (0.36,0.06)
v=a['vertices_mm']
for p in [(0.04,0.06),(0.36,0.06)]:
    d=np.linalg.norm(v-np.array(p),axis=1)
    i=d.argmin()
    print('nearest to',p,'-> node',i,v[i],'dist',d[i], 'runner up', np.sort(d)[1])
print('extent', v.min(axis=0), v.max(axis=0))
c=a['triangles']
centers=v[c].mean(axis=1)
h = (np.abs(centers[:,1])<0.17)&(np.abs(centers[:,0])>=0.31)&(np.abs(centers[:,0])<0.72)
ve= (np.abs(centers[:,0])<0.17)&(np.abs(centers[:,1])>=0.31)&(np.abs(centers[:,1])<0.72)
print('horizontal cells', h.sum(), 'vertical cells', ve.sum(), 'overlap', (h&ve).sum())
print('cell total', len(c))
