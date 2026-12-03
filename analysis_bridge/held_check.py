import sys
sys.path.insert(0,'/workspace/analysis_bridge')
sys.path.insert(0,'/tmp/ohm-wheels')
import numpy as np
from scipy.sparse.linalg import splu
from common import *
from fit import archive_fit, pickup_noise_std

def measured_shot(arc, shot_idx):
    arrays=arc.arrays; rec=arc.recorder
    src=arc.drives[shot_idx]
    v=iq(arrays['voltage_iq'][0,shot_idx])*rec.voltage_mv_per_adu
    cur=iq(arrays['current_iq'][0,shot_idx])*rec.current_ma_per_adu
    clk=arrays['clocks_s'][0,shot_idx]
    vm=arrays['voltage_support'][0,shot_idx]
    im=arrays['current_support'][0,shot_idx]
    vrot=v*np.exp(-2j*np.pi*FREQ_HZ*(clk[:,0]-clk[:,1]))[:,None]
    wired=np.asarray(src.drive_contacts)
    born=cur[:,wired]
    comp=cur.copy(); comp[:,wired]=born-born.sum(axis=1,keepdims=True)/len(wired)
    if src.kind=='distributed':
        ref=comp[:,wired[np.argmax(np.median(np.abs(born),axis=0))]]
    else:
        ref=comp[:,wired[0]]
    unit=comp/ref[:,None]
    pairs=np.asarray(src.receive,int)
    z=[]; stds=[]; stack=[]; drives=[]
    for a,b in pairs:
        take=im[:,wired].all(axis=1) & vm[:,a] & vm[:,b]
        zz=(vrot[take,a]-vrot[take,b])/ref[take]
        z.append(zz.mean()); stds.append(zz.std(ddof=1)); stack.append(zz)
        drives.append(unit[take].mean(axis=0))
    return np.array(z), np.array(stds), pairs, np.array(drives), int(take.sum())

for name in ['horizontal-original','vertical-original','bridge-center-50','bridge-center-515']:
    arc=load_archive(name)
    model=BridgeModel(arc)
    r=archive_fit(name, use_measured_drive=True)
    gamma=model.gamma0.copy(); gamma[model.hmask]+=r['estimate'][0]; gamma[model.vmask]+=r['estimate'][1]
    fac=splu(model.matrix(gamma))
    def term(drv):
        rhs=np.zeros(model.n+model.e+1,dtype=complex); rhs[model.n:model.n+model.e]=drv
        return fac.solve(rhs)[model.n:model.n+model.e]
    print('='*14,name,'held sources',[s.id for s in arc.drives if s.use=='held'])
    for si,src in enumerate(arc.drives):
        if src.use!='held': continue
        z,zstd,pairs,drives,nrep=measured_shot(arc,si)
        # each row has its own (mean) drive pattern
        pred=np.array([(lambda t: t[p[0]]-t[p[1]])(term(d)) for d,p in zip(drives,pairs)])
        resid=(z-pred).real
        print(f' {src.id} rows={len(pairs)} reps={nrep} rms_resid={np.sqrt((resid**2).mean()):.5f} '
              f'max|resid|={np.abs(resid).max():.5f} mean_pickup_repeat_std={zstd.mean():.5f} '
              f'max_standardized={(np.abs(resid)/np.maximum(zstd/np.sqrt(nrep),1e-12)).max():.2f}')
