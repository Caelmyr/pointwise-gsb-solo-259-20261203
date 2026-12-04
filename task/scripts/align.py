#!/usr/bin/env python3
"""Align native per-repeat transfers with thermal-raw cycles; infer signal model."""
import csv
import sys
from pathlib import Path

sys.path.insert(0, "/opt/pointwise-env/site-packages")
sys.path.insert(0, "/workspace")

import numpy as np
from ohmsection.native import parse

ROOT = Path("/workspace/task/extract")


def read_csv(path):
    with open(path, newline="") as f:
        return list(csv.DictReader(f))


def native_repeat_voltages(zip_path):
    """Return dict (source_id, repeat) -> dict with differential I/Q codes for each declared pair and current."""
    arch = parse(Path(zip_path).read_bytes())
    vm = arch.recorder.voltage_mv_per_adu
    im = arch.recorder.current_ma_per_adu
    v = arch.arrays["voltage_iq"]
    i = arch.arrays["current_iq"]
    out = {}
    for si, s in enumerate(arch.drives):
        for r in range(arch.repetitions):
            cur_code = i[0, si, r, s.drive_contacts[0], 0]  # I code at positive drive contact
            cur_q = i[0, si, r, s.drive_contacts[0], 1]
            cur_ma = (cur_code + 1j * cur_q) * im
            pairs = {}
            for (a, b) in s.receive:
                dv_code_i = int(v[0, si, r, a, 0]) - int(v[0, si, r, b, 0])
                dv_code_q = int(v[0, si, r, a, 1]) - int(v[0, si, r, b, 1])
                pairs[(a, b)] = {"dv_code_i": dv_code_i, "dv_code_q": dv_code_q,
                                 "dv_mv": (dv_code_i + 1j * dv_code_q) * vm}
            out[(s.id, r)] = {"cur_ma": cur_ma, "pairs": pairs,
                              "vclock": float(arch.arrays["clocks_s"][0, si, r, 0]),
                              "iclock": float(arch.arrays["clocks_s"][0, si, r, 1])}
    return arch, out


def main():
    pkg = sys.argv[1] if len(sys.argv) > 1 else "pilot-fixture"
    mount = sys.argv[2] if len(sys.argv) > 2 else "low"
    d = ROOT / pkg / mount
    thermal = read_csv(d / "thermal-raw.csv")
    # group thermal by scan sha (zip) and block
    zips = {"positive": d / "positive.zip", "negative": d / "negative.zip"}
    for pol, zp in zips.items():
        arch, nat = native_repeat_voltages(zp)
        sha = arch.sha256
        print(f"\n===== {pkg}/{mount}/{pol} zip sha={sha[:12]} =====")
        trows = [r for r in thermal if r["scan_sha256"] == sha]
        for block in ["bridge-1", "bridge-2", "bridge-3", "bridge-4"]:
            rows = sorted([r for r in trows if r["polarization_block"] == block],
                          key=lambda r: int(r["slot"]))
            sid = block
            sdef = next(s for s in arch.drives if s.id == sid)
            print(f"-- {block} drive={sdef.drive_contacts} recv={sdef.receive} --")
            print("  cyc | t_therm   t_nativeV  dt_ms | nmsI    nmsQ  fieldRel | "
                  "native pair diffCodeI (each pair) | Z_I(Ω)")
            for r in rows:
                c = int(r["slot"])
                if c >= arch.repetitions:
                    continue
                nr = nat[(sid, c)]
                dt = (float(r["scope_tick_s"]) - nr["vclock"]) * 1000
                nms_i = r["north_minus_south_in_phase_adu"]
                nms_q = r["north_minus_south_quadrature_adu"]
                frel = int(r["field_adu"]) - int(r["field_zero_adu"])
                pair_strs = []
                zs = []
                for pair, pv in nr["pairs"].items():
                    z = pv["dv_mv"] / nr["cur_ma"]
                    pair_strs.append(f"E{pair[0]+1}-E{pair[1]+1}:dI={pv['dv_code_i']:6d},dQ={pv['dv_code_q']:6d}")
                    zs.append(f"Z={z.real:+.4f}{z.imag:+.4f}j")
                print(f"  {c:3d} | {float(r['scope_tick_s']):9.4f} {nr['vclock']:9.4f} {dt:+6.2f} | "
                      f"{nms_i:>6s} {nms_q:>6s} {frel:>7d} | " + " | ".join(pair_strs) + " || " + " ; ".join(zs))


if __name__ == "__main__":
    main()
