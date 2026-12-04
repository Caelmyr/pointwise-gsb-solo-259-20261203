#!/usr/bin/env python3
"""Run the hall handover engine over every input outer ZIP and print the verdict map."""
import json
import sys
from pathlib import Path

sys.path.insert(0, "/opt/pointwise-env/site-packages")
sys.path.insert(0, "/workspace")

from ohmsection.hall_handover import evaluate_bytes

INPUTS = Path("/workspace/data/hall-transfer-inputs")
PKGS = ["pilot-fixture"] + [f"receipts-C{i}" for i in range(51, 60)]


def main():
    signed = sys.argv[1] if len(sys.argv) > 1 else None
    only = sys.argv[2] if len(sys.argv) > 2 else None
    for name in PKGS:
        if only and only not in name:
            continue
        raw = (INPUTS / f"{name}.zip").read_bytes()
        rep = evaluate_bytes(raw, f"{name}.zip", signed_use=signed)
        v = rep["receipt_verdict"]
        lab = rep["certificates"]["lab_transfer"]
        mount = rep["certificates"]["mount_polarity"]
        coeff = rep["coefficient"]
        fit = coeff["lab_joint_fit"] or coeff["all_mounts_fit"]
        print(f"\n{'='*78}\n{name}  selected={rep['selected_issuance']}  verdict={v['verdict']} ({v['verdict_label']})")
        if fit:
            print(f"  joint K={fit['K_omega_per_t']:.4f} r={fit['r_bx_over_bz']:+.4f} "
                  f"mounts={fit['mounts_used']} resid_sd={fit['residual_sd_ohm']:.2e}")
        lb = coeff["lab_conservative"]
        mb = coeff["mount_conservative"]
        print(f"  lab track eligible={lab['eligible']} range={lab['coefficient_range_omega_t']} gates={ {k:v for k,v in lab['gates'].items() if not v} or 'ALL PASS'}")
        print(f"  mount track eligible={mount['eligible']} range={mount['coefficient_range_omega_t']} "
              f"edge_status={mount['edge_status']} failed={ {k:v for k,v in mount['gates'].items() if not v} or 'ALL PASS'}")
        sf = rep["same_field"]
        print(f"  same_field allowed={sf['joint_constraint_allowed']} dev={sf.get('max_code_deviation')} bound={sf.get('ratio_change_bound')} reason={sf.get('reason')}")
        for m, s in rep["sessions"].items():
            print(f"    {m:9s} θ={s['angle_deg']:+.3f} lock={s['lock_ok']} edge={s['edge_status']} "
                  f"hK={s['h_corrected_odd_ohm']} Bz={s['bz_abs_t']} usable={s['usable_blocks']} "
                  f"therm={s['thermal_supported_rows']}/{s['thermal_rows']} dtmax={s['timing_max_abs_dt_ms']}")
        for f in v["reject_findings"]:
            print("  REJECT:", f)
        for f in v["supplement_findings"]:
            print("  SUPPLEMENT:", f)
        if name == "pilot-fixture":
            out = Path("/workspace/task/run/pilot-report.json")
            out.write_text(json.dumps(rep, ensure_ascii=False, indent=2, default=str))
            print("  wrote", out)


if __name__ == "__main__":
    main()
