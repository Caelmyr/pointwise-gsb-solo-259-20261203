"""Boundary-bridge work card common physical model.

All units follow the native archives: mm, mV, mA, ohm, siemens.
The 1.25 S calibrated total bridge is modelled as one lumped parallel
branch between the two physical mesh nodes nearest the bench coordinates;
it is never represented as a sheet triangle.
"""
import json
import os
import sys
import zipfile

sys.path.insert(0, '/tmp/ohm-wheels')
sys.path.insert(0, '/workspace')

import numpy as np
from scipy.sparse import coo_matrix, csc_matrix
from scipy.sparse.linalg import splu

from ohmsection.native import parse
from ohmsection.topology import Chamber
from ohmsection.fem import ElectrodeModel, complex_parts, from_parts

INPUT_DIR = '/workspace/data/boundary-bridge-inputs'
FREQ_HZ = 593.0
BRIDGE_G_S = 1.25
BRIDGE_ANCHORS_MM = ((0.04, 0.06), (0.36, 0.06))
BLANK_SIGMA_S = 1.0
SE_THRESHOLD_S = 0.00956
SHUNT_LIMIT = 0.25
# work-card strip definitions
H_BAND = 0.17
R_INNER = 0.31
R_OUTER = 0.72

ARCHIVE_FILES = {
    'horizontal-original': 'horizontal-original.zip',
    'vertical-original': 'vertical-original.zip',
    'bridge-center-50': 'bridge-center-50.zip',
    'bridge-center-515': 'bridge-center-515.zip',
    'horizontal-partition-return': 'horizontal-partition-return.zip',
    'vertical-partition-return': 'vertical-partition-return.zip',
    'horizontal-unwitnessed': 'horizontal-unwitnessed.zip',
}


def load_archive(name):
    path = os.path.join(INPUT_DIR, ARCHIVE_FILES[name])
    with open(path, 'rb') as handle:
        raw = handle.read()
    return parse(raw)


def iq(word):
    return from_parts(word)


def strip_masks(archive):
    chamber = Chamber.from_archive(archive)
    centers = chamber.centers
    x, y = centers[:, 0], centers[:, 1]
    horizontal = (np.abs(y) < H_BAND) & (np.abs(x) >= R_INNER) & (np.abs(x) < R_OUTER)
    vertical = (np.abs(x) < H_BAND) & (np.abs(y) >= R_INNER) & (np.abs(y) < R_OUTER)
    return chamber, horizontal, vertical


class BridgeModel:
    """Blank-sheet complete-electrode FEM plus one lumped bridge branch."""

    def __init__(self, archive, bridge_g=BRIDGE_G_S):
        self.archive = archive
        chamber, hmask, vmask = strip_masks(archive)
        self.chamber = chamber
        self.hmask = hmask
        self.vmask = vmask
        self.base = ElectrodeModel(chamber)
        self.n = self.base.n
        self.e = self.base.e
        self.contact = iq(archive.arrays['contact_iq'][0])
        self.gamma0 = np.full(chamber.size, BLANK_SIGMA_S, dtype=float)
        vertices = chamber.vertices
        self.bridge_nodes = tuple(
            int(np.argmin(np.linalg.norm(vertices - np.asarray(p), axis=1)))
            for p in BRIDGE_ANCHORS_MM)
        self.bridge_g = float(bridge_g)
        self._factor = None

    def matrix(self, gamma=None):
        if gamma is None:
            gamma = self.gamma0
        model = self.base
        gamma = np.asarray(gamma, dtype=complex)
        bulk = (model.stiffness * gamma[:, None, None]).ravel()
        surface = (model.contact_form / self.contact[model.chamber.electrodes.electrode, None, None]).ravel()
        physical = np.arange(self.n, self.n + self.e)
        gauge = np.full(self.e, self.n + self.e)
        rows = np.r_[model.cell_rows, model.contact_rows, physical, gauge]
        cols = np.r_[model.cell_cols, model.contact_cols, gauge, physical]
        data = np.r_[bulk, surface, np.ones(2 * self.e)]
        # lumped bridge branch as a parallel conductance edge
        a, b = self.bridge_nodes
        g = self.bridge_g
        rows = np.r_[rows, [a, b, a, b]]
        cols = np.r_[cols, [a, b, b, a]]
        data = np.r_[data, [g, g, -g, -g]]
        return coo_matrix((data, (rows, cols)),
                          shape=(self.n + self.e + 1,) * 2).tocsc()

    @property
    def factor(self):
        if self._factor is None:
            self._factor = splu(self.matrix())
        return self._factor

    def solve_nodes(self, drive):
        """Drive is an e-vector of terminal currents (A-equivalent, sums to zero)."""
        rhs = np.zeros(self.n + self.e + 1, dtype=complex)
        rhs[self.n:self.n + self.e] = np.asarray(drive, dtype=complex)
        return self.factor.solve(rhs)

    def terminals(self, drive):
        return self.solve_nodes(drive)[self.n:self.n + self.e]

    def transfers(self, drive, pairs):
        term = self.terminals(drive)
        pairs = np.asarray(pairs, int)
        return term[pairs[:, 0]] - term[pairs[:, 1]]

    def bridge_voltage(self, node_potential):
        a, b = self.bridge_nodes
        return node_potential[a] - node_potential[b]

    def sensitivity_cells(self, drive, pairs):
        """d(transfer)/d(gamma_cell) at the blank+bridge operating point."""
        model = self.base
        mesh = self.chamber
        first = self.solve_nodes(drive)
        sense_rows = []
        for a, b in np.asarray(pairs, int):
            probe = np.zeros(self.e, dtype=complex)
            probe[a] = 1.0
            probe[b] = -1.0
            sense_rows.append(self.solve_nodes(probe))
        second = np.stack(sense_rows)
        drive_grad = np.einsum('ti,tik->tk', first[mesh.cells], mesh.gradients)
        sense_grad = np.einsum('rti,tik->rtk', second[:, mesh.cells], mesh.gradients)
        return -mesh.area * np.einsum('tk,rtk->rt', drive_grad, sense_grad)

    def strip_sensitivity(self, drive, pairs):
        cell_sens = self.sensitivity_cells(drive, pairs)
        return cell_sens[:, self.hmask].sum(axis=1), cell_sens[:, self.vmask].sum(axis=1)


def basis_drives(e=16):
    """Orthogonal unit injections N01->N09 and N05->N13."""
    a = np.zeros(e, dtype=complex)
    a[0] = 1.0
    a[8] = -1.0
    b = np.zeros(e, dtype=complex)
    b[4] = 1.0
    b[12] = -1.0
    return a, b


def mixed_drive(angle_deg):
    a, b = basis_drives()
    rad = np.radians(angle_deg)
    return np.cos(rad) * a + np.sin(rad) * b


def field00_pairs(archive):
    return np.asarray(archive.drives[0].receive, int)


def measured_field00(archive):
    """Return per-repeat clock-corrected voltages (mV), currents (mA), masks and
    the mean measured drive normalized by each repetition's actual injected current."""
    arrays = archive.arrays
    rec = archive.recorder
    raw_v = arrays['voltage_iq'][0, 0]
    raw_i = arrays['current_iq'][0, 0]
    voltage = iq(raw_v) * rec.voltage_mv_per_adu
    current = iq(raw_i) * rec.current_ma_per_adu
    vm = arrays['voltage_support'][0, 0]
    im = arrays['current_support'][0, 0]
    clock = arrays['clocks_s'][0, 0]
    rotated = voltage * np.exp(-2j * np.pi * FREQ_HZ * (clock[:, 0] - clock[:, 1]))[:, None]
    wired = np.asarray(archive.drives[0].drive_contacts)
    born = current[:, wired]
    compensated = current.copy()
    drive_error = born.sum(axis=1) / len(wired)
    compensated[:, wired] = born - drive_error[:, None]
    supplied = wired[np.argmax(np.median(np.abs(born), axis=0))]
    reference = compensated[:, supplied]
    unit_drive = compensated / reference[:, None]
    return {
        'voltage_mv': rotated,
        'current_ma': current,
        'voltage_mask': vm,
        'current_mask': im,
        'clock': clock,
        'reference_ma': reference,
        'unit_drive': unit_drive,
        'mean_drive': unit_drive.mean(axis=0),
        'supplied': int(supplied),
    }


def measured_transfers(archive):
    """Mean complex transfer (ohm) for the eight field-00 pickups and repeat stack."""
    data = measured_field00(archive)
    pairs = field00_pairs(archive)
    stack = []
    means = []
    for a, b in pairs:
        take = data['voltage_mask'][:, a] & data['voltage_mask'][:, b]
        vv = data['voltage_mv'][take, a] - data['voltage_mv'][take, b]
        zz = vv / data['reference_ma'][take]
        stack.append(zz)
        means.append(zz.mean())
    return np.asarray(means), np.asarray(stack), pairs
