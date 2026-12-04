#!/usr/bin/env python3
"""Fit bridge calibration scales and infer the hall coefficient model."""
import csv
import sys
from pathlib import Path

sys.path.insert(0, "/opt/pointwise-env/site-packages")
import numpy as np

ROOT = Path("/workspace/task/extract/pilot-fixture")


def read_csv(p):
    with open(p, newline="") as f:
        return list(csv.DictReader(f))


def linfit(x, y):
    x = np.asarray(x, float)
    y = np.asarray(y, float)
    A = np.vstack([x, np.ones_like(x)]).T
    slope, intercept = np.linalg.lstsq(A, y, rcond=None)[0]
    resid = y - (slope * x + intercept)
    return slope, intercept, resid.std(ddof=2), resid


for cal in ["settled-bridge-cal.csv", "cycling-bridge-cal.csv"]:
    rows = read_csv(ROOT / cal)
    dT = [float(r["reference_delta_T_K"]) for r in rows]
    B = [float(r["cert_reference_B_T"]) for r in rows]
    tp = [int(r["thermopile_adu"]) - int(r["thermopile_zero_adu"]) for r in rows]
    op = [int(r["open_source_transverse_adu"]) - int(r["open_source_zero_adu"]) for r in rows]
    mp = [int(r["magnet_probe_adu"]) - int(r["magnet_probe_zero_adu"]) for r in rows]
    print(f"\n===== {cal} ({len(rows)} steps) =====")
    s_tp, b_tp, r_tp, _ = linfit(dT, tp)
    print(f"thermopile:  code-rel = {s_tp:.2f} * dT + {b_tp:.2f}  (resid sd {r_tp:.2f} codes)  => {1/s_tp*1000:.4f} mK/code")
    s_opT, b_opT, r_opT, _ = linfit(dT, op)
    print(f"open-transverse vs dT: code-rel = {s_opT:.2f} * dT + {b_opT:.2f} (resid sd {r_opT:.2f})")
    s_opB, b_opB, r_opB, _ = linfit(B, op)
    print(f"open-transverse vs B : code-rel = {s_opB:.2f} * B + {b_opB:.2f} (resid sd {r_opB:.2f})")
    s_mp, b_mp, r_mp, _ = linfit(B, mp)
    print(f"magnet probe: code-rel = {s_mp:.2f} * B + {b_mp:.2f} (resid sd {r_mp:.2f}) => {1/s_mp*1e3:.4f} mT/code")
    # joint fit op ~ B + dT (collinear -> report)
    X = np.column_stack([B, dT, np.ones(len(B))])
    coef, *_ = np.linalg.lstsq(X, np.array(op), rcond=None)
    print(f"joint op ~ a*B + c*dT + b: a={coef[0]:.1f} c={coef[1]:.1f} b={coef[2]:.1f}")
    # dT vs B relation
    s_db, b_db, r_db, _ = linfit(B, dT)
    print(f"dT = {s_db:.6f}*B + {b_db:.6f} (resid {r_db:.6f})")
    # per-step residuals of open after single dT fit, look at pattern
    print("step residuals op-vs-dT:", np.round(np.array(op) - (s_opT * np.array(dT) + b_opT), 1).tolist())
    print("step residuals tp-vs-dT:", np.round(np.array(tp) - (s_tp * np.array(dT) + b_tp), 1).tolist())
    print("step residuals mp-vs-B :", np.round(np.array(mp) - (s_mp * np.array(B) + b_mp), 1).tolist())
