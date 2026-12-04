#!/usr/bin/env python3
"""Inspect receipt common inner zips: clocks, transfers, and relation to C51 thermal."""
import csv
import sys
from pathlib import Path

sys.path.insert(0, "/opt/pointwise-env/site-packages")
sys.path.insert(0, "/workspace")

import numpy as np
from ohmsection.native import parse

ROOT = Path("/workspace/task/extract")


def read_csv(p):
    with open(p, newline="") as f:
        return list(csv.DictReader(f))


def summarize_zip(zp):
    arch = parse(Path(zp).read_bytes())
    vm = arch.recorder.voltage_mv_per_adu
    im = arch.recorder.current_ma_per_adu
    v = arch.arrays["voltage_iq"]
    i = arch.arrays["current_iq"]
    print(f"ZIP {zp}")
    print(f"  sha={arch.sha256[:16]} visit={arch.visit} title={arch.title} freq={[b.physical_hz for b in arch.bands]} reps={arch.repetitions}")
    print(f"  recorder vm={vm} im={im} noise_v={arch.recorder.voltage_noise_mv} noise_i={arch.recorder.current_noise_ma} clk_unc={arch.recorder.reference_sigma_s}")
    clk = arch.arrays["clocks_s"]
    print(f"  clock voltage per shot rep0: {clk[0,:,0,0].tolist()}")
    print(f"  clock current  per shot rep0: {clk[0,:,0,1].tolist()}")
    for si, s in enumerate(arch.drives):
        print(f"  source {s.id} drive={s.drive_contacts} recv={s.receive}")
        for r in range(arch.repetitions):
            cur = (i[0, si, r, s.drive_contacts[0], 0] + 1j * i[0, si, r, s.drive_contacts[0], 1]) * im
            line = [f"r{r} I={cur.real:+.4f}"]
            for (a, b) in s.receive:
                dv = (v[0, si, r, a, 0] - v[0, si, r, b, 0] + 1j*(v[0, si, r, a, 1]-v[0, si, r, b, 1])) * vm
                z = dv / cur
                line.append(f"E{a+1}-E{b+1}:dV={dv.real:+.5f}{dv.imag:+.5f}mV Z={z.real:+.4f}{z.imag:+.4f}j")
            print("    " + " | ".join(line))
    return arch


if __name__ == "__main__":
    what = sys.argv[1] if len(sys.argv) > 1 else "C51/low/positive"
    pkg, mount, pol = what.split("/")
    zp = ROOT / f"receipts-{pkg}" / mount / f"{pol}.zip" if not pkg.startswith("pilot") else ROOT / "pilot-fixture" / mount / f"{pol}.zip"
    if pkg == "pilot":
        zp = ROOT / "pilot-fixture" / mount / f"{pol}.zip"
    summarize_zip(zp)
