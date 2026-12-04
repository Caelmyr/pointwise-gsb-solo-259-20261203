#!/usr/bin/env python3
"""Conservative interval budget for pilot lab vs mount certificates."""
import sys
from pathlib import Path
sys.path.insert(0, "/opt/pointwise-env/site-packages"); sys.path.insert(0, "/workspace")
import numpy as np
import importlib.util
spec = importlib.util.spec_from_file_location('fk', '/workspace/task/scripts/fit_k.py')
fk = importlib.util.module_from_spec(spec); spec.loader.exec_module(fk)

PKG = "pilot-fixture"
scales = fk.cal_scales(Path("/workspace/task/extract") / PKG)
print("scales", scales)
Ms = {m: fk.mount_h(PKG, m, scales, True) for m in ["low", "near", "high", "installed"]}

B0 = 0.24

def joint_fit(mounts, theta_offsets_deg=None, h_override=None):
    th = np.array([Ms[m]["theta"] for m in mounts])
    if theta_offsets_deg:
        th = th + np.radians(np.array(theta_offsets_deg))
    hK = np.array([Ms[m]["h_K"] for m in mounts]) if h_override is None else h_override
    X = np.column_stack([np.cos(th), np.sin(th)]) * B0
    coef, *_ = np.linalg.lstsq(X, hK, rcond=None)
    return coef[0], coef[1]/coef[0], X @ coef

# baseline tilt3
K0, r0, pred = joint_fit(["low","near","high"])
print(f"baseline tilt3 K={K0:.5f} r={r0:.4f}")
# angle system bound: common +-0.14 deg shift (calibration system)
for off in ([0.14,0.14,0.14], [-0.14,-0.14,-0.14], [0.14,-0.14,0.14], [-0.14,0.14,-0.14]):
    Kk, rr, _ = joint_fit(["low","near","high"], off)
    print(f"  angle off {off}: K={Kk:.5f} r={rr:.4f} dK={Kk-K0:+.5f}")
# per-mount h uncertainty from cycle scatter: recompute SE of h_K odd
for m in ["low","near","high","installed"]:
    p = Ms[m]["pol"]
    # zK per-cycle means already; estimate odd SE from zobs/zth counts
    sp = p["+"]["zobs_se"]; sn = p["-"]["zobs_se"]
    # zth scatter contributes
    print(f"  {m}: zobs SE + {sp:.6f} - {sn:.6f}; zth sd + {p['+']['zth_sd']:.6f} - {p['-']['zth_sd']:.6f}; nth +{p['+']['nth']}")

# Conservative lab interval: point K + envelope of angle system (worst common) + ruler relative margins
# ruler relative 1-sigma combined
s_tp,s_op,s_B = scales
rel_ruler = np.sqrt((22.339/s_tp)**2 + (7.007/s_op)**2 + (4.258/s_B)**2)
print(f"ruler relative 1sigma combined = {rel_ruler*100:.3f}%")
# angle worst-case dK envelope ~ max |dK| from perturbations
dK_angle = 0.0042  # from runs above roughly; compute below precisely
ks = []
for off in ([0.14,0.14,0.14],[-0.14,-0.14,-0.14],[0.14,-0.14,0.14],[-0.14,0.14,-0.14]):
    Kk,_,_ = joint_fit(["low","near","high"], off); ks.append(Kk)
dK_angle = max(abs(k-K0) for k in ks)
print(f"angle system envelope dK={dK_angle:.5f}")
# scatter half margin: 3-sigma of fit? use residual-based SE of K
th=np.array([Ms[m]['theta'] for m in ['low','near','high']]); hK=np.array([Ms[m]['h_K'] for m in ['low','near','high']])
X=np.column_stack([np.cos(th),np.sin(th)])*B0
resid=hK-X@np.array([K0,K0*r0])
dof=1
sigma_fit=np.sqrt((resid@resid)/dof)
XtX_inv=np.linalg.inv(X.T@X)
se_K = sigma_fit*np.sqrt(XtX_inv[0,0])
print(f"fit residual sd={sigma_fit:.6f} SE(K)={se_K:.6f}")
# conservative half-width: angle bound (systematic) + 3*ruler rel*K + 3*se_K + port scatter margin
half = dK_angle + 3*rel_ruler*K0 + 3*se_K + 0.001
print(f"LAB conservative: K_low={K0-half:.4f} K_high={K0+half:.4f} width={2*half:.4f} (gates lo>=0.31 width<=0.031)")

# Mount installed worst-case over r in +-0.30 and angle +-0.14 system
m="installed"; R=Ms[m]
th0=R['theta']
hK_inst=R['h_K']
print(f"\ninstalled hK={hK_inst:.5f} theta={np.degrees(th0):.3f}")
for dth in (-np.radians(0.14),0,np.radians(0.14)):
    t=th0+dth
    for r in (-0.30,0.2203,0.30):
        Bn=B0*(np.cos(t)+r*np.sin(t))
        K=hK_inst/Bn
        print(f"  dth={np.degrees(dth):+.2f} r={r:+.2f} Bn={Bn:.4f} K={K:.4f}")
# conservative mount k_low: max Bn over angle/range + correction uncertainty margin
Bn_max = B0*(np.cos(th0+np.radians(0.14)) + 0.30*np.sin(th0+np.radians(0.14)))  # sin positive at +26
K_inst_point = hK_inst/(B0*(np.cos(th0)+0.2203*np.sin(th0)))
print(f"installed point K(r=0.22)={K_inst_point:.4f}; worst-case K_min over r+-0.30,angle bound = {hK_inst/Bn_max:.4f}")
