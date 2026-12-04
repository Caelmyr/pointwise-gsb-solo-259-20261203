#!/usr/bin/env python3
"""Load inner native hall packages with OhmSection parser; map scan hashes and transfers."""
import hashlib
import json
import sys
from pathlib import Path

sys.path.insert(0, "/opt/pointwise-env/site-packages")
sys.path.insert(0, "/workspace")

import numpy as np
from ohmsection.native import parse


def sha_file(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def load_zip(p):
    raw = Path(p).read_bytes()
    return parse(raw), raw


def main():
    base = Path("/workspace/task/extract/pilot-fixture")
    for mount in ["low", "near", "high", "installed"]:
        print(f"\n########## {mount} ##########")
        for pol in ["positive", "negative"]:
            zp = base / mount / f"{pol}.zip"
            arch, raw = load_zip(zp)
            print(f"-- {mount}/{pol}.zip  file_sha={sha_file(zp)[:16]} archive.sha={arch.sha256[:16]} "
                  f"id={arch.id} visit={arch.visit} title={arch.title}")
            print(f"   bands={[(b.id,b.physical_hz) for b in arch.bands]} reps={arch.repetitions} elec={len(arch.electrodes)}")
            for s in arch.drives:
                print(f"   source {s.id}: drive {s.drive_contacts} nom {s.nominal_ma}mA role={s.use} recv={s.receive}")
            v = arch.arrays["voltage_iq"]  # (bands, shots, reps, elec, 2) int16
            i = arch.arrays["current_iq"]
            vsup = arch.arrays["voltage_support"]
            isup = arch.arrays["current_support"]
            print(f"   voltage_iq shape={v.shape} dtype={v.dtype} supported={int(vsup.sum())}/{vsup.size}")
            print(f"   current_iq shape={i.shape} supported={int(isup.sum())}/{isup.size}")
            vm = arch.recorder.voltage_mv_per_adu
            im = arch.recorder.current_ma_per_adu
            # For each shot, repeat 0: convert codes to mV / mA phasors (I,Q)
            for si, s in enumerate(arch.drives):
                # current at drive electrodes: current_iq indexed by electrode (all 16 recorded?)
                ci = i[0, si, 0]  # (elec,2)
                vi = v[0, si, 0]
                # drive current magnitude from drive contact codes (sum? bipolar: two electrodes)
                d0, d1 = s.drive_contacts
                cur_phasor = (ci[d0, 0] + 1j*ci[d0, 1]) * im  # mA at d0
                cur_other = (ci[d1, 0] + 1j*ci[d1, 1]) * im
                print(f"   [{s.id}] I@drive{d0}={cur_phasor:.4f} mA (codes {ci[d0].tolist()}); "
                      f"@drive{d1}={cur_other:.4f} mA (codes {ci[d1].tolist()})")
                for (a, b) in s.receive:
                    vp = (vi[a, 0] + 1j*vi[a, 1]) * vm  # mV at electrode a relative? codes are per-electrode voltages vs reference
                    vn = (vi[b, 0] + 1j*vi[b, 1]) * vm
                    dv = vp - vn  # mV differential
                    # transfer ohms = V(mV)/I(mA) = ohms
                    z = dv / cur_phasor
                    print(f"      pickup E{a+1}-E{b+1}: Vcodes a={vi[a].tolist()} b={vi[b].tolist()} "
                          f"dV={dv:.4f} mV  Z={z:.4f} Ω  |Z|={abs(z):.4f} phase={np.angle(z,deg=True):.2f}")
            clocks = arch.arrays["clocks_s"]
            print(f"   clocks_s[0,:,0,:]={clocks[0,:,0,:].tolist()}")
            print(f"   clocks_s[0,:,:,0] (voltage clock per rep)={clocks[0,:,:,0].tolist()}")
            print(f"   clocks_s[0,:,:,1] (current clock per rep)={clocks[0,:,:,1].tolist()}")


if __name__ == "__main__":
    main()
