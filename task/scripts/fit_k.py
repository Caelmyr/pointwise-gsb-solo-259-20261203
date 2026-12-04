#!/usr/bin/env python3
"""Compute thermoelectric-corrected Hall h per mount and fit K and Bx/Bz jointly."""
import csv
import sys
from pathlib import Path

sys.path.insert(0, "/opt/pointwise-env/site-packages")
sys.path.insert(0, "/workspace")

import numpy as np
from ohmsection.native import parse

ROOT = Path("/workspace/task/extract")
VS = 2.2e-5
IS = 6.1e-5
AP = 0.028
QMAP = {"bridge-1": +1, "bridge-2": -1, "bridge-3": -1, "bridge-4": +1}


def read_csv(p):
    with open(p, newline="") as f:
        return list(csv.DictReader(f))


def cal_scales(d):
    rows = read_csv(d / "settled-bridge-cal.csv")
    dT = np.array([float(r["reference_delta_T_K"]) for r in rows])
    B = np.array([float(r["cert_reference_B_T"]) for r in rows])
    tp = np.array([int(r["thermopile_adu"]) - 81 for r in rows], float)
    op = np.array([int(r["open_source_transverse_adu"]) - 131 for r in rows], float)
    mp = np.array([int(r["magnet_probe_adu"]) - 93 for r in rows], float)
    s_tp = np.polyfit(dT, tp, 1)[0]
    s_op = np.polyfit(dT, op, 1)[0]
    s_B = np.polyfit(B, mp, 1)[0]
    return s_tp, s_op, s_B


def mount_h(pkg, m, scales, use_thermal=True):
    d = ROOT / pkg / m
    s_tp, s_op, s_B = scales
    mr = read_csv(d / "mount-raw.csv")
    edge = [r for r in mr if r.get("cycle") not in ("", None)]
    codes = np.array([int(r["inclination_adc"]) - int(r["inclination_zero_adc"]) for r in edge], float)
    theta = np.radians(np.median(codes) * AP)
    theta_sd = np.std(codes, ddof=1) * AP
    tr = read_csv(d / "thermal-raw.csv")
    tindex = {(r["scan_sha256"], r["polarization_block"], int(r["slot"])): r for r in tr}
    h = {}
    detail = {}
    for pol, zipname, psign in [("+", "positive.zip", +1), ("-", "negative.zip", -1)]:
        arch = parse((d / zipname).read_bytes())
        v = arch.arrays["voltage_iq"]; i = arch.arrays["current_iq"]
        zobs, zth = [], []
        bz = []
        for si, s in enumerate(arch.drives):
            if s.id not in ("bridge-1", "bridge-2"):
                continue
            for r in range(arch.repetitions):
                iX = int(i[0, si, r, 0, 0]) * IS
                vY = (int(v[0, si, r, 4, 0]) - int(v[0, si, r, 12, 0])) * VS
                zobs.append(vY / iX)
                trow = tindex.get((arch.sha256, s.id, r))
                if trow is not None and trow["north_minus_south_in_phase_adu"] != "" and trow.get("thermal_support") == "1" and use_thermal:
                    t = float(trow["north_minus_south_in_phase_adu"]) - int(trow["thermopile_zero_adu"])
                    v_th = (t / s_tp) * s_op * VS
                    zth.append(v_th / iX)  # signed canonical
                if trow is not None and trow["field_adu"] != "":
                    bz.append((int(trow["field_adu"]) - int(trow["field_zero_adu"])) / s_B * psign)
        zobs = np.array(zobs); zth = np.array(zth)
        zK = zobs - zth if len(zth) == len(zobs) and use_thermal else zobs
        h[pol] = dict(zobs=zobs.mean(), zth=zth.mean() if len(zth) else 0.0, zK=zK.mean(),
                      zobs_se=zobs.std(ddof=1) / np.sqrt(len(zobs)),
                      zth_sd=zth.std(ddof=1) if len(zth) > 1 else 0.0, n=len(zobs), nth=len(zth),
                      Bz=np.mean(bz) if bz else None, Bz_sd=np.std(bz, ddof=1) if len(bz) > 1 else 0.0)
    h_raw_odd = (h["+"]["zobs"] - h["-"]["zobs"]) / 2
    h_th_odd = (h["+"]["zth"] - h["-"]["zth"]) / 2
    h_K_odd = (h["+"]["zK"] - h["-"]["zK"]) / 2
    return dict(theta=theta, theta_deg=np.degrees(theta), theta_sd_deg=theta_sd,
                h_raw=h_raw_odd, h_th=h_th_odd, h_K=h_K_odd, pol=h,
                Bz=h["+"]["Bz"])


def main():
    pkg = sys.argv[1] if len(sys.argv) > 1 else "pilot-fixture"
    scales = cal_scales(ROOT / pkg)
    print(f"scales: s_tp={scales[0]:.2f} codes/K  s_op={scales[1]:.2f} codes/K  s_B={scales[2]:.2f} codes/T")
    Ms = {}
    for m in ["low", "near", "high", "installed"]:
        R = mount_h(pkg, m, scales, True)
        Ms[m] = R
        print(f"\n{m:9s} θ={R['theta_deg']:+.3f}±{R['theta_sd_deg']:.3f}° Bz={R['Bz']:+.5f}T")
        print(f"   Zobs(+)={R['pol']['+']['zobs']:+.5f} Zobs(-)={R['pol']['-']['zobs']:+.5f}")
        print(f"   Zth (+)={R['pol']['+']['zth']:+.5f} (sd {R['pol']['+']['zth_sd']:.5f},n{R['pol']['+']['nth']}) "
              f"Zth (-)={R['pol']['-']['zth']:+.5f}")
        print(f"   h_raw_odd={R['h_raw']:.5f}  h_th_odd={R['h_th']:.5f}  h_K_corrected={R['h_K']:.5f}")
    # joint fit K,r over tilt trio from corrected h
    for label, mounts in [("tilt3", ["low", "near", "high"]), ("all4", ["low", "near", "high", "installed"])]:
        th = np.array([Ms[m]["theta"] for m in mounts])
        hK = np.array([Ms[m]["h_K"] for m in mounts])
        B0 = 0.24
        X = np.column_stack([np.cos(th), np.sin(th)]) * B0
        coef, *_ = np.linalg.lstsq(X, hK, rcond=None)
        K, Kr = coef[0], coef[1] / coef[0]
        pred = X @ coef
        print(f"\nFIT {label}: K={K:.4f} Ω/T  r=Bx/Bz={Kr:+.4f}  resid={np.round(hK-pred,5).tolist()} sd={ (hK-pred).std(ddof=2):.5f}")
        # per-mount K with fitted r
        for m, t, hh in zip(mounts, th, hK):
            Bn = B0 * (np.cos(t) + Kr * np.sin(t))
            print(f"   {m:9s} Bn={Bn:+.5f} T  K_m={hh/Bn:.4f}")
    # naive (no thermal correction) fit
    th = np.array([Ms[m]["theta"] for m in ["low", "near", "high"]])
    hraw = np.array([Ms[m]["h_raw"] for m in ["low", "near", "high"]])
    X = np.column_stack([np.cos(th), np.sin(th)]) * 0.24
    coef, *_ = np.linalg.lstsq(X, hraw, rcond=None)
    print(f"\nNAIVE uncorrected tilt3: K={coef[0]:.4f} r={coef[1]/coef[0]:+.4f} resid={np.round(hraw-X@coef,5).tolist()}")


if __name__ == "__main__":
    main()
