#!/usr/bin/env python3
"""Compact verdict-relevant evidence table across all hall packages."""
import csv
import sys
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path("/workspace/task/extract")
PKGS = ["pilot-fixture"] + [f"receipts-C{i}" for i in range(51, 60)]


def read_csv(path):
    if not path.exists():
        return None
    with open(path, newline="") as f:
        return list(csv.DictReader(f))


def edge_qc(rows, expected_cycles):
    if rows is None:
        return "NO mount-raw"
    edges = [r for r in rows if r.get("cycle") not in ("", None)]
    cells = defaultdict(list)
    for r in edges:
        cells[(r["source_slot"], r["coil_state"])].append(r)
    problems = []
    freq_ok = True
    for key, rs in sorted(cells.items()):
        cycles = sorted(int(r["cycle"]) for r in rs)
        if len(rs) != expected_cycles or cycles != list(range(expected_cycles)):
            problems.append(f"cell{key}:cycles n={len(rs)} set={cycles[:3]}..{cycles[-3:] if cycles else []}")
        for r in rs:
            if r["edge_detector_support"] != "1":
                problems.append(f"cell{key} cyc{r['cycle']}: UNSUPPORTED adc='{r['edge_latch_adc']}'")
            elif r["edge_latch_adc"] != "" and int(r["edge_latch_adc"]) < 500:
                problems.append(f"cell{key} cyc{r['cycle']}: LOWADC {r['edge_latch_adc']}")
        ts = sorted(float(r["clock_s"]) for r in rs)
        dts = [b - a for a, b in zip(ts, ts[1:]) if 0 < b - a < 1.0]
        if dts:
            med = sorted(dts)[len(dts) // 2]
            f = 1 / med
            if not (7.8 <= f <= 8.2) and expected_cycles == 24:
                freq_ok = False
                problems.append(f"cell{key}:freq {f:.3f} outside 7.8-8.2")
            if not (3.0 <= f <= 3.5) and expected_cycles == 5:
                freq_ok = False
                problems.append(f"cell{key}:freq {f:.3f} outside 3.0-3.5")
    # clamp lock during edge rows
    bad_clamp = [r for r in edges if r["clamp_interlock_adc"] == "" or int(r["clamp_interlock_adc"]) <= 500]
    if bad_clamp:
        problems.append(f"edge rows with clamp<=500: {len(bad_clamp)} e.g. t={bad_clamp[0]['clock_s']} code={bad_clamp[0]['clamp_interlock_adc']}")
    return "; ".join(problems) if problems else "OK"


def thermal_qc(rows):
    if rows is None:
        return "NO thermal-raw"
    problems = []
    if len(rows) != 40 and len(rows) != 192:
        problems.append(f"n_rows={len(rows)}")
    for i, r in enumerate(rows):
        if r.get("thermal_support") != "1":
            problems.append(f"row{i} unsupported")
        for col in ("north_minus_south_in_phase_adu", "field_adu", "thermopile_zero_adu", "scan_sha256", "scope_tick_s"):
            if r.get(col) in (None, ""):
                problems.append(f"row{i} blank {col}")
    return "; ".join(problems[:8]) if problems else "OK"


def main():
    for pkg in PKGS:
        d = ROOT / pkg
        print(f"\n### {pkg}")
        tilt = read_csv(d / "tilt-session-relative-field.csv")
        if tilt is None:
            print("  tilt: FILE MISSING")
        else:
            vals = [(r["mount"], int(r["relative_transverse_monitor_adu"]), r.get("radius_guard_online")) for r in tilt]
            codes = [v[1] for v in vals]
            dev = max(codes) - min(codes) if codes else None
            print(f"  tilt={vals} dev_codes={dev} ratio_bound={dev*0.0007:.5f} gate_pass={dev*0.0007<=0.004 if dev is not None else False}")
        for m, exp in [("low", 5), ("near", 5), ("high", 5), ("installed", 24)]:
            mp = d / m / "mount-raw.csv"
            tp = d / m / "thermal-raw.csv"
            print(f"  {m:9s} mount: {edge_qc(read_csv(mp), exp)}")
            print(f"  {m:9s} therm: {thermal_qc(read_csv(tp))}")
        # missing files?
        all_expected = ["notice.json", "bench-clock-gates.csv", "cycling-bridge-cal.csv",
                        "settled-bridge-cal.csv", "tilt-session-relative-field.csv"]
        for m in ["low", "near", "high", "installed"]:
            all_expected += [f"{m}/positive.zip", f"{m}/negative.zip", f"{m}/mount-raw.csv", f"{m}/thermal-raw.csv"]
        missing = [f for f in all_expected if not (d / f).exists()]
        if missing:
            print(f"  MISSING FILES: {missing}")


if __name__ == "__main__":
    main()
