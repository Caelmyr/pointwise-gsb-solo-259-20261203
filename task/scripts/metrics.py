#!/usr/bin/env python3
"""Detailed per-package hall evidence metrics (exploration for the handover model)."""
import csv
import statistics as st
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path("/workspace/task/extract")
PKGS = ["pilot-fixture"] + [f"receipts-C{i}" for i in range(51, 60)]
MOUNTS = ["low", "near", "high", "installed"]


def read_csv(path):
    if not path.exists():
        return None
    with open(path, newline="") as f:
        return list(csv.DictReader(f))


def angle_deg(inc_adc, zero_adc, cal_per_count=0.028):
    return (inc_adc - zero_adc) * cal_per_count


def mount_metrics(rows):
    if rows is None:
        return {"missing": True}
    edges = [r for r in rows if r.get("cycle") not in ("", None)]
    m = {"n_rows": len(rows), "n_edges": len(edges)}
    # steady inclination: use rows with coil_state==1 edge rows (locked period) median
    inc_rel = [int(r["inclination_adc"]) - int(r["inclination_zero_adc"]) for r in edges
               if r.get("inclination_adc")]
    m["inc_rel_median"] = st.median(inc_rel) if inc_rel else None
    m["angle_median_deg"] = angle_deg(st.median(inc_rel), 0) if inc_rel else None  # already relative
    m["clamp_codes"] = Counter(r["clamp_interlock_adc"] for r in rows)
    # per slot x coil state
    cells = defaultdict(list)
    for r in edges:
        cells[(r["source_slot"], r["coil_state"])].append(r)
    cell_stats = {}
    for key, rs in sorted(cells.items()):
        adcs = [int(r["edge_latch_adc"]) for r in rs if r["edge_latch_adc"] != ""]
        sup = [r for r in rs if r["edge_detector_support"] == "1"]
        unsup = [r for r in rs if r["edge_detector_support"] != "1"]
        low_sup = [r for r in sup if r["edge_latch_adc"] != "" and int(r["edge_latch_adc"]) < 500]
        ts = sorted(float(r["clock_s"]) for r in rs)
        dts = [b - a for a, b in zip(ts, ts[1:]) if 0 < b - a < 1.0]  # within-cycle cadence only
        freq = 1 / st.median(dts) if dts else None
        cycles = sorted(int(r["cycle"]) for r in rs)
        cell_stats[f"slot{key[0]}/coil{key[1]}"] = {
            "n": len(rs), "cycles": (min(cycles), max(cycles), len(set(cycles))),
            "edge_adc_min": min(adcs) if adcs else None, "edge_adc_max": max(adcs) if adcs else None,
            "supported": len(sup), "unsupported": len(unsup),
            "supported_low_lt500": len(low_sup),
            "cadence_hz": round(freq, 4) if freq else None,
            "low_examples": [(r["cycle"], r["clock_s"], r["edge_latch_adc"]) for r in low_sup[:3]],
            "unsup_examples": [(r["cycle"], r["clock_s"], r["edge_latch_adc"], r["edge_detector_support"]) for r in unsup[:3]],
        }
    m["cells"] = cell_stats
    m["scan_shas"] = sorted({r["scan_sha256"] for r in edges if r["scan_sha256"]})
    return m


def thermal_metrics(rows):
    if rows is None:
        return {"missing": True}
    out = {"n_rows": len(rows), "support_counts": Counter(r.get("thermal_support", "") for r in rows)}
    # group by scan sha + polarization block
    groups = defaultdict(list)
    for r in rows:
        groups[(r["scan_sha256"][:12], r["polarization_block"])].append(r)
    g = {}
    for key, rs in sorted(groups.items()):
        ip = [float(r["north_minus_south_in_phase_adu"]) for r in rs if r["north_minus_south_in_phase_adu"] != ""]
        iq = [float(r["north_minus_south_quadrature_adu"]) for r in rs if r["north_minus_south_quadrature_adu"] != ""]
        fld = [int(r["field_adu"]) - int(r["field_zero_adu"]) for r in rs if r["field_adu"] != ""]
        tz = Counter(r["thermopile_zero_adu"] for r in rs)
        sup0 = [r for r in rs if r.get("thermal_support") != "1"]
        g[f"{key[0]}/{key[1]}"] = {
            "n": len(rs), "nms_I_mean": round(st.mean(ip), 1) if ip else None,
            "nms_I_sd": round(st.pstdev(ip), 1) if len(ip) > 1 else 0,
            "nms_Q_mean": round(st.mean(iq), 1) if iq else None,
            "field_rel_mean": round(st.mean(fld), 1) if fld else None,
            "thermo_zero": dict(tz), "unsupported": len(sup0),
            "slots": sorted({r["slot"] for r in rs}),
        }
    out["groups"] = g
    return out


def main():
    only = __import__("sys").argv[1] if len(__import__("sys").argv) > 1 else None
    for pkg in PKGS:
        if only and only not in pkg:
            continue
        pdir = ROOT / pkg
        print(f"\n================ {pkg} ================")
        tilt = read_csv(pdir / "tilt-session-relative-field.csv")
        if tilt is None:
            print("  TILT FILE MISSING")
        else:
            vals = [(r["mount"], int(r["relative_transverse_monitor_adu"]), r["radius_guard_online"]) for r in tilt]
            print(f"  tilt relative: {vals}")
            if len(vals) >= 2:
                codes = [v[1] for v in vals]
                print(f"    max |diff| codes={max(codes)-min(codes)} -> ratio bound {(max(codes)-min(codes))*0.0007:.5f} (gate 0.004)")
        gates = read_csv(pdir / "bench-clock-gates.csv")
        if gates:
            unsettled = [r for r in gates if r["settled"] != "1"]
            settled = [r for r in gates if r["settled"] == "1"]
            print(f"  clock gates: {len(gates)} events, settled={len(settled)}, unsettled={len(unsettled)}")
        for m in MOUNTS:
            print(f"  -- {m} --")
            mm = mount_metrics(read_csv(pdir / m / "mount-raw.csv"))
            if mm.get("missing"):
                print("    mount-raw MISSING")
            else:
                print(f"    mount rows={mm['n_rows']} edges={mm['n_edges']} angle_med={mm['angle_median_deg']}° "
                      f"clamp={dict(mm['clamp_codes'])} scans={[s[:12] for s in mm['scan_shas']]}")
                for ck, cs in mm["cells"].items():
                    flag = ""
                    if cs["unsupported"]:
                        flag += f" UNSUP={cs['unsupported']}{cs['unsup_examples']}"
                    if cs["supported_low_lt500"]:
                        flag += f" LOW<500={cs['supported_low_lt500']}{cs['low_examples']}"
                    print(f"      {ck}: n={cs['n']} cyc={cs['cycles']} adc=[{cs['edge_adc_min']},{cs['edge_adc_max']}] "
                          f"sup={cs['supported']} freq={cs['cadence_hz']}{flag}")
            tm = thermal_metrics(read_csv(pdir / m / "thermal-raw.csv"))
            if tm.get("missing"):
                print("    thermal MISSING")
            else:
                print(f"    thermal rows={tm['n_rows']} support={dict(tm['support_counts'])}")
                for gk, g in tm["groups"].items():
                    print(f"      {gk}: n={g['n']} nmsI={g['nms_I_mean']}±{g['nms_I_sd']} Q={g['nms_Q_mean']} "
                          f"fieldRel={g['field_rel_mean']} tzero={g['thermo_zero']} unsup={g['unsupported']} slots={g['slots']}")


if __name__ == "__main__":
    main()
