#!/usr/bin/env python3
"""Fit commutation-normalized nms response vs tilt projection; infer gain and Bx ratio."""
import csv
import sys
from collections import defaultdict
from pathlib import Path

sys.path.insert(0, "/opt/pointwise-env/site-packages")
import numpy as np

ROOT = Path("/workspace/task/extract")
ANGLE_PER_CODE = 0.028


def read_csv(p):
    with open(p, newline="") as f:
        return list(csv.DictReader(f))


def package_M(pkg):
    d = ROOT / pkg
    out = {}
    for m in ["low", "near", "high", "installed"]:
        # angle from mount-raw locked edge rows median relative codes
        mr = read_csv(d / m / "mount-raw.csv")
        inc_rel = [int(r["inclination_adc"]) - int(r["inclination_zero_adc"])
                   for r in mr if r.get("cycle") not in ("", None) and r.get("inclination_adc")]
        ang_codes = np.median(inc_rel)
        theta = np.radians(ang_codes * ANGLE_PER_CODE)
        theta_sd_codes = np.std(inc_rel, ddof=1)
        # thermal: commutation normalize by p*q
        tr = read_csv(d / m / "thermal-raw.csv")
        qmap = {"bridge-1": +1, "bridge-2": -1, "bridge-3": -1, "bridge-4": +1}
        vals = []
        per_group = []
        for r in tr:
            if r["north_minus_south_in_phase_adu"] == "" or r.get("thermal_support") != "1":
                continue
            sha = r["scan_sha256"]
            # polarity from field rel sign
            frel = int(r["field_adu"]) - int(r["field_zero_adu"])
            p = 1 if frel > 0 else -1
            q = qmap[r["polarization_block"]]
            z = int(r["thermopile_zero_adu"])
            n = float(r["north_minus_south_in_phase_adu"]) - z
            M = n * p * q
            vals.append(M)
            per_group.append((sha[:12], r["polarization_block"], int(r["slot"]), n, p, q, M))
        out[m] = {"theta_deg": np.degrees(theta), "theta_sd_deg": theta_sd_codes * ANGLE_PER_CODE,
                  "M_mean": float(np.mean(vals)), "M_sd": float(np.std(vals, ddof=1)) if len(vals) > 1 else 0,
                  "n": len(vals), "rows": per_group}
    return out


def fit_projection(Ms, thetas, label):
    """M = a cosθ + b sinθ ; returns a,b,r,G, residuals."""
    c = np.cos(thetas)
    s = np.sin(thetas)
    X = np.column_stack([c, s])
    coef, res, *_ = np.linalg.lstsq(X, Ms, rcond=None)
    a, b = coef
    pred = X @ coef
    resid = Ms - pred
    r = b / a
    G = a / 0.24  # per T if B0=0.24
    print(f"  [{label}] fit M = {a:.2f} cosθ + {b:.2f} sinθ  -> r=Bx/Bz={r:+.4f}  gain G={G:.1f} codes/T(per B0=0.24)")
    print(f"    residuals codes: {np.round(resid,2).tolist()}  resid sd={resid.std(ddof=2):.2f}")
    # implied K if M is hall voltage code and scale chain unknown yet
    return a, b, r, G, resid


if __name__ == "__main__":
    pkgs = ["pilot-fixture"] + [f"receipts-C{i}" for i in range(51, 60)]
    only = sys.argv[1] if len(sys.argv) > 1 else None
    for pkg in pkgs:
        if only and only not in pkg:
            continue
        M = package_M(pkg)
        print(f"\n=== {pkg} ===")
        for m, v in M.items():
            print(f"  {m:9s} θ={v['theta_deg']:+8.3f}° (obs sd {v['theta_sd_deg']:.3f})  M={v['M_mean']:8.2f}±{v['M_sd']:6.1f} codes n={v['n']}")
        tilt_m = ["low", "near", "high"]
        thetas = np.array([np.radians(M[m]["theta_deg"]) for m in tilt_m])
        Ms = np.array([M[m]["M_mean"] for m in tilt_m])
        fit_projection(Ms, thetas, "tilt trio")
        thetas4 = np.array([np.radians(M[m]["theta_deg"]) for m in ["low", "near", "high", "installed"]])
        Ms4 = np.array([M[m]["M_mean"] for m in ["low", "near", "high", "installed"]])
        fit_projection(Ms4, thetas4, "all four")
