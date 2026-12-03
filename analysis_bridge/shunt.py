"""External back-line shunt fraction from the partition-return evidence.

Rules from the work card:
- pair only same angle / band / drive / actually supported repetitions;
- external shunt clock vs current clock may differ by at most 0.001 s and at
  least 8 reliable pairs are required;
- branch ADC words -> mV with the receiver voltage gain, divide by the actual
  shunt resistance (0.08 ohm) for complex mA;
- rotate the branch phasor back to the current clock with
  exp(-i*2*pi*f*(t_shunt - t_current));
- scale the unit-injection FEM bridge current to each repetition's own
  measured complex injection current;
- total bridge current = finite-element voltage difference between the two
  physical bridge nodes * 1.25 S (same parallel branch, mA);
- in-phase projected fraction
  Re(sum conj(I_bridge) * I_external) / sum |I_bridge|^2;
- accept only if the fraction is at most 0.25 and the return terminal
  voltages agree under the same fitted sheet.
"""
import sys

sys.path.insert(0, '/workspace/analysis_bridge')
sys.path.insert(0, '/tmp/ohm-wheels')
import numpy as np
from scipy.sparse.linalg import splu

from common import (BRIDGE_G_S, FREQ_HZ, INPUT_DIR, SHUNT_LIMIT, BridgeModel,
                    field00_pairs, iq, load_archive, measured_field00,
                    measured_transfers)

CLOCK_TOLERANCE_S = 0.001
MIN_PAIRS = 8

RETURN_PLAN = {
    'horizontal-original': ('horizontal-partition-return',
                            'horizontal-partition-return-shunt-clock.npy'),
    'vertical-original': ('vertical-partition-return',
                          'vertical-partition-return-shunt-clock.npy'),
}


def return_drive_stacks(arc):
    """Per-repetition measured normalized drive and reference injection (mA)."""
    data = measured_field00(arc)
    return data['unit_drive'], data['reference_ma'], data['voltage_mask']


def external_currents(arc, shunt_clock):
    """Branch recorder phasors moved back onto the current clock, mA."""
    rec = arc.recorder
    codes = iq(arc.arrays['branch_shunt_iq'][0, 0])
    support = arc.arrays['branch_support'][0, 0]
    voltage_mv = codes * rec.voltage_mv_per_adu
    current_ma = voltage_mv / rec.shunt_ohms
    current_clock = arc.arrays['clocks_s'][0, 0][:, 1]
    delta = shunt_clock[0, 0] - current_clock
    rotated = current_ma * np.exp(-1j * 2 * np.pi * FREQ_HZ * delta)
    return rotated, support, delta


def shunt_fraction(original_name):
    return_name, clock_file = RETURN_PLAN[original_name]
    original = load_archive(original_name)
    returned = load_archive(return_name)
    shunt_clock = np.load(f'{INPUT_DIR}/{clock_file}')

    assert original.manifest['analog_mixer_actual_degrees'] == \
        returned.manifest['analog_mixer_actual_degrees']
    assert len(original.bands) == len(returned.bands) == 1

    model = BridgeModel(returned)
    unit_drives, reference_ma, voltage_mask = return_drive_stacks(returned)
    ext_ma, branch_support, clock_delta = external_currents(returned, shunt_clock)

    current_support = returned.arrays['current_support'][0, 0]
    wired = np.asarray(returned.drives[0].drive_contacts)
    accepted = current_support[:, wired].all(axis=1) & branch_support
    accepted &= np.abs(clock_delta) <= CLOCK_TOLERANCE_S

    # blank+bridge operating point for the unit-injection bridge voltage
    factor = splu(model.matrix())

    def node_potential(drive):
        rhs = np.zeros(model.n + model.e + 1, dtype=complex)
        rhs[model.n:model.n + model.e] = drive
        return factor.solve(rhs)

    bridge_total = []
    external = []
    pair_rows = []
    for rep in np.flatnonzero(accepted):
        node = node_potential(unit_drives[rep])
        unit_bridge_v = model.bridge_voltage(node)  # mV per mA of reference
        bridge_i = BRIDGE_G_S * unit_bridge_v * reference_ma[rep]  # mA
        if abs(bridge_i) == 0.0:
            continue
        bridge_total.append(bridge_i)
        external.append(ext_ma[rep])
        pair_rows.append({
            'repetition': int(rep),
            'clock_delta_s': float(clock_delta[rep]),
            'reference_injection_ma': [reference_ma[rep].real, reference_ma[rep].imag],
            'bridge_current_ma': [bridge_i.real, bridge_i.imag],
            'external_current_ma': [ext_ma[rep].real, ext_ma[rep].imag],
        })
    bridge_total = np.asarray(bridge_total)
    external = np.asarray(external)
    numerator = np.sum(np.conj(bridge_total) * external).real
    denominator = np.sum(np.abs(bridge_total) ** 2)
    fraction = numerator / denominator
    # also per-pair ratios for the record
    per_pair = (np.conj(bridge_total) * external).real / np.abs(bridge_total) ** 2

    # return terminal-voltage cross check against the original fit
    from fit import archive_fit
    fit = archive_fit(original_name, use_measured_drive=True)
    gamma = model.gamma0.copy()
    gamma[model.hmask] += fit['estimate'][0]
    gamma[model.vmask] += fit['estimate'][1]
    fitted_factor = splu(model.matrix(gamma))

    def terminals(drive):
        rhs = np.zeros(model.n + model.e + 1, dtype=complex)
        rhs[model.n:model.n + model.e] = drive
        return fitted_factor.solve(rhs)[model.n:model.n + model.e]

    pairs = field00_pairs(returned)
    z_return, _, _ = measured_transfers(returned)
    mean_drive = unit_drives.mean(axis=0)
    term = terminals(mean_drive)
    z_pred = np.asarray([term[a] - term[b] for a, b in pairs])
    terminal_rms = float(np.sqrt(np.mean(((z_return - z_pred).real) ** 2)))
    terminal_max = float(np.max(np.abs((z_return - z_pred).real)))

    report = {
        'original_archive': original_name,
        'return_archive': return_name,
        'shunt_clock_member': clock_file,
        'actual_mixer_degrees': returned.manifest['analog_mixer_actual_degrees'],
        'frequency_hz': FREQ_HZ,
        'reliable_pair_count': int(len(bridge_total)),
        'minimum_required_pairs': MIN_PAIRS,
        'max_abs_clock_delta_s': float(np.abs(clock_delta[accepted]).max()),
        'clock_tolerance_s': CLOCK_TOLERANCE_S,
        'shunt_resistance_ohm': float(returned.recorder.shunt_ohms),
        'bridge_conductance_s': BRIDGE_G_S,
        'in_phase_fraction': float(fraction),
        'per_pair_fraction': per_pair.tolist(),
        'limit': SHUNT_LIMIT,
        'accepted': bool(fraction <= SHUNT_LIMIT and len(bridge_total) >= MIN_PAIRS),
        'terminal_rms_residual_ohm': terminal_rms,
        'terminal_max_residual_ohm': terminal_max,
        'pairs': pair_rows,
        'mean_bridge_current_ma': [float(bridge_total.real.mean()), float(bridge_total.imag.mean())],
        'mean_external_current_ma': [float(external.real.mean()), float(external.imag.mean())],
    }
    return report


if __name__ == '__main__':
    for name in RETURN_PLAN:
        report = shunt_fraction(name)
        print('=' * 20, name)
        for key in ('return_archive', 'reliable_pair_count', 'max_abs_clock_delta_s',
                    'in_phase_fraction', 'limit', 'accepted',
                    'terminal_rms_residual_ohm', 'terminal_max_residual_ohm',
                    'mean_bridge_current_ma', 'mean_external_current_ma'):
            print(f'  {key}: {report[key]}')
        print('  per-pair fractions:', np.round(report['per_pair_fraction'], 4))
