"""Joint two-strip conductance-increment fit and angle-range analysis.

Work card:
- eight adjacent field-00 pickups, never touching drive electrodes;
- blank 1.0 S sheet, measured finite contacts, 1.25 S lumped bridge branch;
- one sheet-conductance increment per strip, both increments unknown;
- pickup noise: independent per-column sample std of 拾取原噪声.csv (ohm);
  mean of 12 independent repeats -> std/sqrt(12);
- standard errors from the joint covariance diagonal; if the two
  directions are not independently constrained the pseudo-inverse diagonal
  is not accepted as a measured precision.
"""
import csv
import sys

sys.path.insert(0, '/workspace/analysis_bridge')
sys.path.insert(0, '/tmp/ohm-wheels')
import numpy as np

from common import (FREQ_HZ, INPUT_DIR, SE_THRESHOLD_S, BridgeModel,
                    basis_drives, field00_pairs, load_archive,
                    measured_transfers, mixed_drive)

NOISE_CSV = f'{INPUT_DIR}/拾取原噪声.csv'


def pickup_noise_std():
    rows = []
    with open(NOISE_CSV, encoding='utf-8-sig') as handle:
        reader = csv.reader(handle)
        header = next(reader)
        for row in reader:
            rows.append([float(value) for value in row[1:]])
    data = np.asarray(rows)
    return header, data.std(axis=0, ddof=1), data.mean(axis=0)


def build_basis(model, pairs):
    a, b = basis_drives()
    ha, va = model.strip_sensitivity(a, pairs)
    hb, vb = model.strip_sensitivity(b, pairs)
    return (ha, va), (hb, vb)


def mixed_sensitivity(basis_a, basis_b, angle_deg):
    rad = np.radians(angle_deg)
    h = np.cos(rad) * basis_a[0] + np.sin(rad) * basis_b[0]
    v = np.cos(rad) * basis_a[1] + np.sin(rad) * basis_b[1]
    return h, v


def wls_fit(delta, sens_h, sens_v, sigma):
    """Real WLS with two unknowns. Returns estimate, SEs, diagnostics."""
    design = np.column_stack((sens_h.real, sens_v.real))
    weight = 1.0 / np.asarray(sigma) ** 2
    aw = design * weight[:, None]
    information = aw.T @ design
    rank = int(np.linalg.matrix_rank(information))
    covariance = np.linalg.pinv(information)
    estimate = covariance @ (aw.T @ delta.real)
    residual = delta.real - design @ estimate
    chi2 = float(np.sum(weight * residual ** 2))
    se = np.sqrt(np.maximum(np.diag(covariance), 0.0))
    return {
        'estimate': estimate,
        'se': se,
        'covariance': covariance,
        'rank': rank,
        'independent': rank == 2,
        'chi2': chi2,
        'residual': residual,
        'design': design,
    }


def archive_fit(name, use_measured_drive=False):
    arc = load_archive(name)
    model = BridgeModel(arc)
    pairs = field00_pairs(arc)
    header, std120, noise_mean = pickup_noise_std()
    sigma = std120 / np.sqrt(12)
    z_meas, stack, _ = measured_transfers(arc)
    angle = arc.manifest['analog_mixer_actual_degrees']
    if use_measured_drive:
        from common import measured_field00
        drive = measured_field00(arc)['mean_drive']
        sh, sv = model.strip_sensitivity(drive, pairs)
        z_base = model.transfers(drive, pairs)
    else:
        basis_a, basis_b = build_basis(model, pairs)
        sh, sv = mixed_sensitivity(basis_a, basis_b, angle)
        z_base = model.transfers(mixed_drive(angle), pairs)
    delta = z_meas - z_base
    result = wls_fit(delta, sh, sv, sigma)
    result.update({
        'name': name,
        'angle': angle,
        'delta': delta,
        'sigma': sigma,
        'z_base': z_base,
        'z_meas': z_meas,
    })
    return result


def angle_scan(name, angles=None):
    arc = load_archive(name)
    model = BridgeModel(arc)
    pairs = field00_pairs(arc)
    _, std120, _ = pickup_noise_std()
    sigma = std120 / np.sqrt(12)
    basis_a, basis_b = build_basis(model, pairs)
    if angles is None:
        angles = np.linspace(0.0, 90.0, 901)
    rows = []
    for angle in angles:
        sh, sv = mixed_sensitivity(basis_a, basis_b, float(angle))
        design = np.column_stack((sh.real, sv.real))
        information = (design / sigma[:, None] ** 2).T @ design
        rank = int(np.linalg.matrix_rank(information))
        cov = np.linalg.pinv(information)
        se = np.sqrt(np.maximum(np.diag(cov), 0.0))
        rows.append((float(angle), se[0], se[1], rank))
    return np.asarray(rows)


def passing_ranges(scan, threshold=SE_THRESHOLD_S):
    """Closed angle intervals where each strip's joint SE meets the gate."""
    angles = scan[:, 0]
    # columns: 1 = horizontal SE, 2 = vertical SE, 3 = rank
    intervals = {}
    for col, label in ((1, 'horizontal'), (2, 'vertical')):
        ok = (scan[:, col] <= threshold) & (scan[:, 3] == 2)
        edges = np.flatnonzero(ok)
        ranges = []
        if len(edges):
            starts = [edges[0]]
            splits = np.flatnonzero(np.diff(edges) > 1)
            begins = np.r_[edges[0], edges[splits + 1]]
            ends = np.r_[edges[splits], edges[-1]]
            for lo, hi in zip(begins, ends):
                ranges.append((float(angles[lo]), float(angles[hi])))
        intervals[label] = ranges
    return intervals


if __name__ == '__main__':
    for name in ['horizontal-original', 'vertical-original',
                 'bridge-center-50', 'bridge-center-515']:
        print('=' * 18, name)
        for measured in (False, True):
            r = archive_fit(name, use_measured_drive=measured)
            tag = 'measured-drive' if measured else 'ideal-mix  '
            print(f" [{tag}] angle={r['angle']:6.2f}  dgh={r['estimate'][0]:8.4f} +/- {r['se'][0]:.5f} S"
                  f"   dgv={r['estimate'][1]:8.4f} +/- {r['se'][1]:.5f} S"
                  f"   rank={r['rank']} chi2={r['chi2']:.2f} dof~6"
                  f"   pass={'YES' if r['independent'] and max(r['se'])<=SE_THRESHOLD_S else 'NO'}")
        print('  residual (ideal):', np.round(r['residual'], 5))
