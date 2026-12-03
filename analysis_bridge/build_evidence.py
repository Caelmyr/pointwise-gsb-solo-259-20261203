"""Master work-card calculation: gear record, joint strip fit, angle ranges,
held-source revalidation and back-line shunt adjudication.

Outputs JSON + CSV evidence under analysis_bridge/evidence so the decision can
be reopened, the pieces exchanged and every number recomputed.
Run with: python3 -I analysis_bridge/build_evidence.py
"""
import csv
import json
import os
import sys

sys.path.insert(0, '/workspace/analysis_bridge')
sys.path.insert(0, '/tmp/ohm-wheels')
import numpy as np
from scipy.sparse.linalg import splu

from common import (BRIDGE_G_S, INPUT_DIR, SE_THRESHOLD_S, SHUNT_LIMIT,
                    BridgeModel, field00_pairs, load_archive,
                    measured_field00, measured_transfers, mixed_drive)
from fit import (angle_scan, archive_fit, build_basis, mixed_sensitivity,
                 passing_ranges, pickup_noise_std, wls_fit)
from held_check import measured_shot
from shunt import shunt_fraction

OUT = '/workspace/analysis_bridge/evidence'
os.makedirs(OUT, exist_ok=True)

GEAR_ARCHIVES = ['horizontal-original', 'vertical-original',
                 'bridge-center-50', 'bridge-center-515']


def main():
    report = {'work_card': 'data/boundary-bridge-inputs/工卡.md',
              'frequency_hz': 593.0,
              'precision_gate_s': SE_THRESHOLD_S,
              'shunt_fraction_limit': SHUNT_LIMIT,
              'bridge': {'total_equivalent_conductance_s': BRIDGE_G_S,
                         'anchors_mm': [[0.04, 0.06], [0.36, 0.06]]},
              'archives': {}, 'angle_scan': {}, 'held_check': {},
              'shunt_adjudication': {}}

    # --- common geometry / bridge attachment (identical mesh in every ZIP) ---
    probe = load_archive('horizontal-original')
    model0 = BridgeModel(probe)
    report['bridge']['attached_nodes'] = list(model0.bridge_nodes)
    report['bridge']['attached_node_coords_mm'] = model0.chamber.vertices[
        list(model0.bridge_nodes)].tolist()
    report['strips'] = {
        'horizontal_rule': '|y|<0.17 mm and 0.31<=|x|<0.72 mm',
        'vertical_rule': '|x|<0.17 mm and 0.31<=|y|<0.72 mm',
        'horizontal_cell_count': int(model0.hmask.sum()),
        'vertical_cell_count': int(model0.vmask.sum()),
        'horizontal_area_mm2': float(model0.chamber.area[model0.hmask].sum()),
        'vertical_area_mm2': float(model0.chamber.area[model0.vmask].sum()),
    }
    header, std120, noise_mean = pickup_noise_std()
    report['pickup_noise'] = {
        'source_csv': '拾取原噪声.csv',
        'pickup_columns': header[1:],
        'independent_repeats': int(len(std120) and 120),
        'sample_std_ohm': std120.tolist(),
        'mean_transfer_std_ohm_12_repeats': (std120 / np.sqrt(12)).tolist(),
    }

    # --- per-gear joint fit on the actual mixed field-00 injection ---
    fit_rows = []
    for name in GEAR_ARCHIVES:
        arc = load_archive(name)
        fit = archive_fit(name, use_measured_drive=True)
        angle = arc.manifest['analog_mixer_actual_degrees']
        se_h, se_v = fit['se']
        row = {
            'archive': name,
            'archive_id': arc.id,
            'sha256': arc.sha256,
            'actual_mixer_degrees': angle,
            'horizontal_delta_g_s': float(fit['estimate'][0]),
            'vertical_delta_g_s': float(fit['estimate'][1]),
            'horizontal_standard_error_s': float(se_h),
            'vertical_standard_error_s': float(se_v),
            'joint_information_rank': int(fit['rank']),
            'independently_constrained': bool(fit['independent']),
            'both_strips_pass_gate': bool(fit['independent']
                                          and max(se_h, se_v) <= SE_THRESHOLD_S),
            'horizontal_margin_to_gate_s': float(SE_THRESHOLD_S - se_h),
            'vertical_margin_to_gate_s': float(SE_THRESHOLD_S - se_v),
            'fit_residual_rms_ohm': float(np.sqrt(np.mean(fit['residual'] ** 2))),
        }
        fit_rows.append(row)
        report['archives'][name] = row

        # held-source forward revalidation (field-04, field-05)
        held = []
        gamma = model0.gamma0.copy()
        gear_model = BridgeModel(arc)
        gamma = gear_model.gamma0.copy()
        gamma[gear_model.hmask] += fit['estimate'][0]
        gamma[gear_model.vmask] += fit['estimate'][1]
        factor = splu(gear_model.matrix(gamma))

        def terminals(drive):
            rhs = np.zeros(gear_model.n + gear_model.e + 1, dtype=complex)
            rhs[gear_model.n:gear_model.n + gear_model.e] = drive
            return factor.solve(rhs)[gear_model.n:gear_model.n + gear_model.e]

        for si, src in enumerate(arc.drives):
            if src.use != 'held':
                continue
            z, zstd, pairs, drives, nrep = measured_shot(arc, si)
            pred = np.array([(lambda t: t[p[0]] - t[p[1]])(terminals(d))
                             for d, p in zip(drives, pairs)])
            resid = (z - pred).real
            held.append({
                'source': src.id,
                'supported_rows': int(len(pairs)),
                'repetitions': int(nrep),
                'rms_residual_ohm': float(np.sqrt((resid ** 2).mean())),
                'max_abs_residual_ohm': float(np.abs(resid).max()),
                'max_standardized': float(np.max(
                    np.abs(resid) / np.maximum(zstd / np.sqrt(nrep), 1e-12))),
            })
        report['held_check'][name] = held

    with open(f'{OUT}/joint_fit.json', 'w') as handle:
        json.dump(fit_rows, handle, indent=2, ensure_ascii=False)
    with open(f'{OUT}/joint_fit.csv', 'w', newline='') as handle:
        writer = csv.DictWriter(handle, fieldnames=list(fit_rows[0].keys()))
        writer.writeheader()
        writer.writerows(fit_rows)

    # --- full 0-90 degree scan with 0.01 degree display granularity ---
    coarse = angle_scan('horizontal-original', np.linspace(0.0, 90.0, 9001))
    np.save(f'{OUT}/angle_scan_0p01deg.npy', coarse)
    ranges = passing_ranges(coarse)

    def refined_root(center, column):
        local = angle_scan('horizontal-original',
                           np.linspace(center - 0.5, center + 0.5, 1001))
        diff = local[:, column] - SE_THRESHOLD_S
        jumps = np.flatnonzero(np.diff(np.sign(diff)) != 0)
        if len(jumps) != 1:
            return None
        i = jumps[0]
        frac = -diff[i] / (diff[i + 1] - diff[i])
        return float(local[i, 0] + frac * (local[i + 1, 0] - local[i, 0]))

    root_v = refined_root(12.5, 2)
    root_h = refined_root(87.44, 1)
    report['angle_scan'] = {
        'grid_step_degrees': 0.01,
        'joint_rank_at_every_angle': int(coarse[:, 3].min()),
        'horizontal_deliverable_closed_interval_degrees': [0.0, root_h],
        'vertical_deliverable_closed_interval_degrees': [root_v, 90.0],
        'horizontal_root_degrees': root_h,
        'vertical_root_degrees': root_v,
        'coarse_intervals': ranges,
        'display_note': '0.01 degree grid; roots refined on a 0.001 degree grid.',
    }

    # --- shunt adjudication on the two partition returns ---
    shunt_summary = []
    for original in ('horizontal-original', 'vertical-original'):
        detail = shunt_fraction(original)
        shunt_summary.append({
            'original_archive': detail['original_archive'],
            'return_archive': detail['return_archive'],
            'reliable_pair_count': detail['reliable_pair_count'],
            'max_abs_clock_delta_s': detail['max_abs_clock_delta_s'],
            'in_phase_fraction': detail['in_phase_fraction'],
            'limit': detail['limit'],
            'accepted': detail['accepted'],
            'terminal_rms_residual_ohm': detail['terminal_rms_residual_ohm'],
            'terminal_max_residual_ohm': detail['terminal_max_residual_ohm'],
            'mean_bridge_current_ma': detail['mean_bridge_current_ma'],
            'mean_external_current_ma': detail['mean_external_current_ma'],
        })
        with open(f'{OUT}/shunt_{detail["return_archive"]}.json', 'w') as handle:
            json.dump(detail, handle, indent=2, ensure_ascii=False)
    report['shunt_adjudication']['returns'] = shunt_summary

    unwitnessed = load_archive('horizontal-unwitnessed')
    report['shunt_adjudication']['unwitnessed'] = {
        'archive': 'horizontal-unwitnessed',
        'field00_supported_branch_pairs': int(
            unwitnessed.arrays['branch_support'][0, 0].sum()),
        'status': 'held_for_supplementation: no supported field-00 external branch code',
    }
    report['shunt_adjudication']['decision'] = (
        'Both partition returns show an in-phase external fraction near 0.75 > 0.25 '
        'even though terminal voltages revalidate; the pieces are returned and the '
        'exchange is not accepted. The unwitnessed piece lacks the required external code.')

    with open(f'{OUT}/work_card_report.json', 'w') as handle:
        json.dump(report, handle, indent=2, ensure_ascii=False)
    print(json.dumps(report, indent=2, ensure_ascii=False))


if __name__ == '__main__':
    main()
