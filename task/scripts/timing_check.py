#!/usr/bin/env python3
"""Check cross-record timing alignment and join completeness for a package/mount."""
import csv
import sys
from collections import defaultdict
from pathlib import Path

sys.path.insert(0, "/opt/pointwise-env/site-packages")
sys.path.insert(0, "/workspace")
import numpy as np
from ohmsection.native import parse

ROOT = Path("/workspace/task/extract")


def read_csv(p):
    with open(p, newline="") as f:
        return list(csv.DictReader(f))


def check(pkg, m):
    d = ROOT / pkg / m
    mr = read_csv(d / "mount-raw.csv")
    tr = read_csv(d / "thermal-raw.csv")
    print(f"\n===== {pkg}/{m} =====")
    # native clocks per zip/block/rep
    native_clock = {}
    for pol, zf in [("+", "positive.zip"), ("-", "negative.zip")]:
        arch = parse((d / zf).read_bytes())
        for si, s in enumerate(arch.drives):
            for r in range(arch.repetitions):
                native_clock[(arch.sha256, s.id, r)] = float(arch.arrays["clocks_s"][0, si, r, 0])
    # thermal -> native dt
    dts = []
    missing_native = 0
    for r in tr:
        c = int(r["slot"])
        key = (r["scan_sha256"], r["polarization_block"], c)
        nv = native_clock.get(key)
        if nv is None:
            missing_native += 1
            continue
        dt = (float(r["scope_tick_s"]) - nv) * 1000
        dts.append(abs(dt))
    print(f"thermal<->native: rows={len(tr)} matched={len(dts)} missing={missing_native} "
          f"max|dt|={max(dts):.3f}ms mean={np.mean(dts):.3f}")
    # mount edges -> thermal by (sha, slot->block, cycle, coil->pol)
    q = {0: "bridge-1", 1: "bridge-2", 2: "bridge-3", 3: "bridge-4"}
    tindex = {(r["scan_sha256"], r["polarization_block"], int(r["slot"])): r for r in tr}
    edge = [r for r in mr if r.get("cycle") not in ("", None)]
    max_dt_mt = []
    no_thermal = 0
    for e in edge:
        block = q[int(e["source_slot"])]
        cyc = int(e["cycle"])
        trow = tindex.get((e["scan_sha256"], block, cyc))
        if trow is None:
            no_thermal += 1
            continue
        max_dt_mt.append(abs(float(e["clock_s"]) - float(trow["scope_tick_s"])) * 1000)
    print(f"mount-edge<->thermal: edges={len(edge)} matched={len(max_dt_mt)} no_thermal={no_thermal} "
          f"max|dt|={max(max_dt_mt) if max_dt_mt else 0:.3f}ms")
    # scan sha coverage: every mount/thermal sha is one of the zips
    import hashlib
    zip_shas = {hashlib.sha256((d / zf).read_bytes()).hexdigest() for zf in ["positive.zip", "negative.zip"]}
    shas_mount = {e["scan_sha256"] for e in edge if e["scan_sha256"]}
    shas_therm = {r["scan_sha256"] for r in tr if r["scan_sha256"]}
    print(f"zip shas present: {[s[:12] for s in zip_shas]}")
    print(f"mount shas unknown: {[s[:12] for s in shas_mount - zip_shas]}; thermal unknown: {[s[:12] for s in shas_therm - zip_shas]}")
    # clock spans
    print(f"mount clock span: {min(float(e['clock_s']) for e in edge):.3f} .. {max(float(e['clock_s']) for e in edge):.3f}")
    print(f"thermal tick span: {min(float(r['scope_tick_s']) for r in tr):.3f} .. {max(float(r['scope_tick_s']) for r in tr):.3f}")


if __name__ == "__main__":
    pkg = sys.argv[1] if len(sys.argv) > 1 else "pilot-fixture"
    for m in (sys.argv[2].split(",") if len(sys.argv) > 2 else ["low", "near", "high", "installed"]):
        check(pkg, m)
