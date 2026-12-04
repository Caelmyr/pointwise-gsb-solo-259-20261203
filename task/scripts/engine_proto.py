#!/usr/bin/env python3
"""Prototype hall handover engine: full chain from outer package dir to K interval."""
import csv
import json
import statistics as st
import sys
from collections import defaultdict
from pathlib import Path

sys.path.insert(0, "/opt/pointwise-env/site-packages")
sys.path.insert(0, "/workspace")

import numpy as np
from ohmsection.native import parse

ROOT = Path("/workspace/task/extract")
VS = 2.2e-5   # mV per native voltage code (from manifest recorder)
IS = 6.1e-5   # mA per native current code
ANG_DEG_PER_CODE = 0.028
ANG_SYS_BOUND_DEG = 0.14
REL_MON_PER_CODE = 0.0007
REL_GATE = 0.004
BX_FRAME = 0.30
LAB_K_LO = 0.31
LAB_WIDTH = 0.031
MOUNT_K_LO = 0.28
QMAP = {"bridge-1": +1, "bridge-2": -1, "bridge-3": -1, "bridge-4": +1}


def read_csv(path):
    if not Path(path).exists():
        return None
    with open(path, newline="") as f:
        return list(csv.DictReader(f))


def fit_slope(x, y):
    x = np.asarray(x, float); y = np.asarray(y, float)
    A = np.vstack([x, np.ones_like(x)]).T
    coef, *_ = np.linalg.lstsq(A, y, rcond=None)
    pred = A @ coef
    resid = y - pred
    sd = float(resid.std(ddof=2)) if len(y) > 2 else 0.0
    # slope standard error
    sxx = float(((x - x.mean()) ** 2).sum())
    se_slope = sd / np.sqrt(sxx) if sxx > 0 else 0.0
    return float(coef[0]), float(coef[1]), sd, float(se_slope)


def load_cal(d):
    settled = read_csv(d / "settled-bridge-cal.csv")
    cycling = read_csv(d / "cycling-bridge-cal.csv")
    cal = {}
    for name, rows in [("settled", settled), ("cycling", cycling)]:
        dT = [float(r["reference_delta_T_K"]) for r in rows]
        B = [float(r["cert_reference_B_T"]) for r in rows]
        tp = [int(r["thermopile_adu"]) - int(r["thermopile_zero_adu"]) for r in rows]
        op = [int(r["open_source_transverse_adu"]) - int(r["open_source_zero_adu"]) for r in rows]
        mp = [int(r["magnet_probe_adu"]) - int(r["magnet_probe_zero_adu"]) for r in rows]
        s_tp, b_tp, sd_tp, se_tp = fit_slope(dT, tp)
        s_op, b_op, sd_op, se_op = fit_slope(dT, op)
        s_B, b_B, sd_B, se_B = fit_slope(B, mp)
        cal[name] = dict(s_tp=s_tp, b_tp=b_tp, sd_tp=sd_tp, se_tp=se_tp,
                         s_op=s_op, b_op=b_op, sd_op=sd_op, se_op=se_op,
                         s_B=s_B, b_B=b_B, sd_B=sd_B, se_B=se_B)
    return cal


def native_xy_transfers(zip_path):
    """Return per (block, repeat/cycle) canonical Z_XY (X drive E0->E8, Y pickup E4-E12)
    for the original wiring blocks bridge-1/2 only, plus all-block oriented data."""
    arch = parse(Path(zip_path).read_bytes())
    v = arch.arrays["voltage_iq"]; i = arch.arrays["current_iq"]
    out = {}
    for si, s in enumerate(arch.drives):
        for r in range(arch.repetitions):
            # canonical X current at electrode index 0 (E01)
            iX_code = int(i[0, si, r, 0, 0])
            iX_mA = iX_code * IS
            # Y pickup V(E05 idx4)-V(E13 idx12), I component
            vY_code = int(v[0, si, r, 4, 0]) - int(v[0, si, r, 12, 0])
            vY_mV = vY_code * VS
            z_xy = vY_mV / iX_mA if abs(iX_mA) > 1e-9 else None
            # X pickup V(E01 idx0)-V(E09 idx8) for swapped blocks
            vX_code = int(v[0, si, r, 0, 0]) - int(v[0, si, r, 8, 0])
            iY_code = int(i[0, si, r, 4, 0])  # canonical Y current at E05
            iY_mA = iY_code * IS
            z_yx = (vX_code * VS) / iY_mA if abs(iY_mA) > 1e-9 else None
            out[(s.id, r)] = dict(z_xy=z_xy, z_yx=z_yx, iX_mA=iX_mA, iY_mA=iY_mA,
                                  vY_code=vY_code, vX_code=vX_code,
                                  vclock=float(arch.arrays["clocks_s"][0, si, r, 0]))
    return arch, out


def analyze_package(pkg, verbose=True):
    d = ROOT / pkg
    cal = load_cal(d)
    c = cal["settled"]  # primary rulers
    tilt_rel = read_csv(d / "tilt-session-relative-field.csv") or []
    tilt_mon = {r["mount"]: int(r["relative_transverse_monitor_adu"]) for r in tilt_rel}
    tilt_dev = max(tilt_mon.values()) - min(tilt_mon.values()) if tilt_mon else None
    same_field_ok = tilt_dev is not None and tilt_dev * REL_MON_PER_CODE <= REL_GATE

    result = {"package": pkg, "cal": {k: {kk: round(vv, 6) for kk, vv in v.items()} for k, v in cal.items()},
              "tilt_monitor": tilt_mon, "tilt_dev_codes": tilt_dev, "same_field_ok": same_field_ok,
              "mounts": {}}

    for m in ["low", "near", "high", "installed"]:
        md = d / m
        mr = read_csv(md / "mount-raw.csv")
        tr = read_csv(md / "thermal-raw.csv")
        # angle from locked edge rows
        edge_rows = [r for r in mr if r.get("cycle") not in ("", None)]
        inc_rel = np.array([int(r["inclination_adc"]) - int(r["inclination_zero_adc"]) for r in edge_rows
                            if r.get("inclination_adc")], float)
        theta_codes_med = float(np.median(inc_rel))
        theta_deg = theta_codes_med * ANG_DEG_PER_CODE
        theta_obs_sd_deg = float(np.std(inc_rel, ddof=1) * ANG_DEG_PER_CODE) if len(inc_rel) > 2 else 0.0
        # clamp lock during certified edges
        clamp_codes = [int(r["clamp_interlock_adc"]) for r in edge_rows if r.get("clamp_interlock_adc")]
        lock_ok = all(cd > 500 for cd in clamp_codes) and len(clamp_codes) > 0
        # edge QC
        edge_problems = []
        cells = defaultdict(list)
        for r in edge_rows:
            cells[(r["source_slot"], r["coil_state"])].append(r)
        edge_stats = {}
        for key, rs in sorted(cells.items()):
            unsup = [r for r in rs if r["edge_detector_support"] != "1"]
            low = [r for r in rs if r["edge_detector_support"] == "1" and r["edge_latch_adc"] != ""
                   and int(r["edge_latch_adc"]) < 500]
            ts = sorted(float(r["clock_s"]) for r in rs)
            dts = [b - a for a, b in zip(ts, ts[1:]) if 0 < b - a < 1.0]
            freq = 1 / st.median(dts) if dts else None
            edge_stats[f"{key[0]}/{key[1]}"] = dict(n=len(rs), unsup=len(unsup), low=len(low), freq=freq)
            if unsup:
                edge_problems.append(f"unsupported edge cell{key}:{len(unsup)}")
            if low:
                edge_problems.append(f"low-adc edge cell{key} cyc{low[0]['cycle']} adc={low[0]['edge_latch_adc']}")
        # native zips
        pos_arch, pos_nat = native_xy_transfers(md / "positive.zip")
        neg_arch, neg_nat = native_xy_transfers(md / "negative.zip")
        # thermal rows indexed by (sha12, block, slot)
        tindex = {}
        for r in tr:
            tindex[(r["scan_sha256"], r["polarization_block"], int(r["slot"]))] = r
        # Per-polarity canonical Z_XY mean over bridge-1/2 blocks and cycles
        def polarity_z(arch, nat, pol_sign):
            zs = []
            th_corr = []  # thermoelectric equivalent resistance per matched cycle
            matched = 0
            thermal_ok = 0
            for block in ["bridge-1", "bridge-2"]:
                sid = block
                for r in range(arch.repetitions):
                    key = (sid, r)
                    if key not in nat:
                        continue
                    z = nat[key]["z_xy"]
                    if z is None:
                        continue
                    zs.append(z)
                    # thermal row join by full sha
                    trrow = tindex.get((arch.sha256, block, r))
                    if trrow is not None and trrow["north_minus_south_in_phase_adu"] != "" and trrow.get("thermal_support") == "1":
                        thermal_ok += 1
                        n_codes = float(trrow["north_minus_south_in_phase_adu"]) - int(trrow["thermopile_zero_adu"])
                        # signed dT in K (thermopile ruler); magnitude commutes with p*q
                        dT = n_codes / c["s_tp"]
                        # thermoelectric transverse voltage in mV via open ruler * VS
                        v_th_mV = dT * c["s_op"] * VS
                        i_ma = abs(nat[key]["iX_mA"])
                        z_th = v_th_mV / i_ma if i_ma > 1e-9 else 0.0
                        # sign alignment: thermal commutes as p*q; canonical Z_XY already flips with current
                        # bridge-1 q=+1, bridge-2 q=-1 ; polarity p from zip sign
                        sign = pol_sign * QMAP[block]
                        th_corr.append(sign * z_th)
                        matched += 1
            return np.array(zs), np.array(th_corr), matched, thermal_ok
        zp, thp, mp_n, thok_p = polarity_z(pos_arch, pos_nat, +1)
        zn, thn, mn_n, thok_n = polarity_z(neg_arch, neg_nat, -1)
        zP_mean = float(np.mean(zp)) if len(zp) else None
        zN_mean = float(np.mean(zn)) if len(zn) else None
        # field Bz mean from thermal field channel (all rows)
        bz_vals = []
        for r in tr:
            if r["field_adu"] != "":
                bz_vals.append((int(r["field_adu"]) - int(r["field_zero_adu"])) / c["s_B"])
        bz_mean = float(np.mean(bz_vals)) if bz_vals else None
        bz_abs = abs(bz_mean) if bz_mean is not None else None
        mount_result = dict(theta_deg=theta_deg, theta_obs_sd_deg=theta_obs_sd_deg, lock_ok=lock_ok,
                            edge_problems=edge_problems, edge_stats=edge_stats,
                            zXY_pos=zP_mean, zXY_neg=zN_mean,
                            n_z_pos=len(zp), n_z_neg=len(zn),
                            thermal_matched_pairs=min(thok_p, thok_n),
                            Bz_T=bz_mean, Bz_abs_T=bz_abs,
                            th_corr_pos_mean=float(np.mean(thp)) if len(thp) else None,
                            th_corr_neg_mean=float(np.mean(thn)) if len(thn) else None,
                            th_corr_pos_sd=float(np.std(thp, ddof=1)) if len(thp) > 1 else 0.0,
                            th_corr_neg_sd=float(np.std(thn, ddof=1)) if len(thn) > 1 else 0.0)
        result["mounts"][m] = mount_result
        if verbose:
            print(f"\n-- {pkg}/{m} --")
            print(f"  θ={theta_deg:+.3f}±obs{theta_obs_sd_deg:.3f}° lock={lock_ok} Bz={bz_mean:+.5f}T")
            print(f"  Z_XY(+)={zP_mean:+.5f} (n={len(zp)})  Z_XY(-)={zN_mean:+.5f} (n={len(zn)})")
            print(f"  thermCorr Zth(+)={mount_result['th_corr_pos_mean']:+.5f}±{mount_result['th_corr_pos_sd']:.5f} "
                  f"Zth(-)={mount_result['th_corr_neg_mean']:+.5f}±{mount_result['th_corr_neg_sd']:.5f} matched={mount_result['thermal_matched_pairs']}")
            print(f"  edge_problems={edge_problems or 'none'}")
    return result


if __name__ == "__main__":
    pkg = sys.argv[1] if len(sys.argv) > 1 else "pilot-fixture"
    r = analyze_package(pkg)
    print("\nCAL settled:", {k: round(v, 3) for k, v in r["cal"]["settled"].items()})
    print("same_field_ok:", r["same_field_ok"], "dev:", r["tilt_dev_codes"])
