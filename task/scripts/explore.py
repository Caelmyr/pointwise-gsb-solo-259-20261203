#!/usr/bin/env python3
"""Explore hall-transfer input packages: summarize CSV shapes and key columns."""
import csv
import json
import sys
from pathlib import Path

ROOT = Path("/workspace/task/extract")


def read_csv(path):
    with open(path, newline="") as f:
        rows = list(csv.DictReader(f))
    return rows


def summarize_mount(path):
    rows = read_csv(path)
    cols = rows[0].keys() if rows else []
    print(f"  mount-raw: {len(rows)} rows; columns={list(cols)}")
    # coil states
    from collections import Counter
    print("  coil_state counts:", Counter(r["coil_state"] for r in rows))
    # rows with cycle edges
    edges = [r for r in rows if r.get("cycle") not in ("", None)]
    print(f"  cycle edge rows: {len(edges)}")
    if edges:
        slots = Counter((r["source_slot"], r["coil_state"]) for r in edges)
        print("  (source_slot, coil_state) counts:", dict(sorted(slots.items())))
        cycles_by_slot = {}
        for r in edges:
            cycles_by_slot.setdefault(r["source_slot"], []).append(int(r["cycle"]))
        for slot, cycs in sorted(cycles_by_slot.items()):
            print(f"    slot {slot}: n={len(cycs)} cycles min={min(cycs)} max={max(cycs)} "
                  f"unique={len(set(cycs))} support={Counter(r['edge_detector_support'] for r in edges if r['source_slot']==slot)}")
        # edge adc stats per slot
        for slot in sorted(cycles_by_slot):
            sub = [r for r in edges if r["source_slot"] == slot]
            adcs = [int(r["edge_latch_adc"]) for r in sub if r["edge_latch_adc"] != ""]
            sup = [r for r in sub if r["edge_detector_support"] == "1"]
            unsup = [r for r in sub if r["edge_detector_support"] != "1"]
            low = [r for r in sup if int(r["edge_latch_adc"]) < 500]
            print(f"    slot {slot}: edge_adc min={min(adcs)} max={max(adcs)} "
                  f"supported={len(sup)} unsupported={len(unsup)} supported&adc<500={len(low)}")
            for r in low[:6]:
                print(f"      LOW-EDGE cycle={r['cycle']} t={r['clock_s']} adc={r['edge_latch_adc']} sha={r['scan_sha256'][:12]}")
            for r in unsup[:6]:
                print(f"      UNSUPPORTED cycle={r['cycle']} t={r['clock_s']} adc={r['edge_latch_adc']} support={r['edge_detector_support']}")
        # clocks / cadence per slot
        for slot in sorted(cycles_by_slot):
            ts = [float(r["clock_s"]) for r in edges if r["source_slot"] == slot]
            ts.sort()
            dts = [b - a for a, b in zip(ts, ts[1:])]
            if dts:
                import statistics
                print(f"    slot {slot}: t0={ts[0]:.4f} t1={ts[-1]:.4f} dt median={statistics.median(dts):.5f} "
                      f"freq~{1/statistics.median(dts):.3f} Hz dt min={min(dts):.5f} max={max(dts):.5f}")
        # inclination
        inc = [(float(r["clock_s"]), int(r["inclination_adc"]), int(r["inclination_zero_adc"])) for r in rows if r["inclination_adc"]]
        if inc:
            vals = [a - z for _, a, z in inc]
            print(f"  inclination relative codes: min={min(vals)} max={max(vals)} mean={sum(vals)/len(vals):.1f}")
            print(f"    first few: {inc[:3]}")
        # clamp interlock
        ci = Counter(r["clamp_interlock_adc"] for r in rows)
        print("  clamp_interlock_adc values:", dict(ci))
        # scan shas
        shas = Counter(r["scan_sha256"] for r in edges if r["scan_sha256"])
        print("  scan_sha groups:", {k[:12]: v for k, v in shas.items()})


def summarize_thermal(path):
    rows = read_csv(path)
    print(f"  thermal-raw: {len(rows)} rows; columns={list(rows[0].keys()) if rows else []}")
    for r in rows[:4]:
        print("   ", dict(r))
    if len(rows) > 4:
        print("    ...")
        for r in rows[-3:]:
            print("   ", dict(r))


def main():
    pkgs = sorted(p for p in ROOT.iterdir() if p.is_dir() and p.name.startswith(("pilot", "receipts")))
    target = sys.argv[1] if len(sys.argv) > 1 else None
    for pkg in pkgs:
        if target and target not in pkg.name:
            continue
        print(f"\n================ PACKAGE {pkg.name} ================")
        notice = pkg / "notice.json"
        if notice.exists():
            print("notice:", json.loads(notice.read_text()))
        for top in ["bench-clock-gates.csv", "cycling-bridge-cal.csv", "settled-bridge-cal.csv",
                    "tilt-session-relative-field.csv"]:
            p = pkg / top
            if p.exists():
                rows = read_csv(p)
                print(f"-- {top}: {len(rows)} rows cols={list(rows[0].keys())}")
                if top == "tilt-session-relative-field.csv":
                    for r in rows:
                        print("   ", dict(r))
                if top == "bench-clock-gates.csv":
                    for r in rows:
                        print("   ", dict(r))
        for mount in ["low", "near", "high", "installed"]:
            md = pkg / mount
            if not md.exists():
                continue
            print(f"-- mount dir {mount} --")
            mp = md / "mount-raw.csv"
            if mp.exists():
                summarize_mount(mp)
            tp = md / "thermal-raw.csv"
            if tp.exists():
                summarize_thermal(tp)


if __name__ == "__main__":
    main()
