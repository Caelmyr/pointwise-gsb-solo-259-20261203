"""Hall transverse coupon · fixture handover sheet (检具交接单).

The handover chain reads a complete hall-transfer outer package (the pilot trial
package or one of the ``receipts-C*.zip`` acceptance returns):

* the inner native ``ohmsection-electrode-archive/1`` positive/negative field
  packages give the ordinary four-terminal port transfers (Complex transfer /
  Reciprocity consistency) and the signed actual voltage/current I/Q;
* the per-mount ``thermal-raw.csv`` carries the same-pickup north-minus-south
  independent temperature-difference codes and the axial magnet-probe codes,
  linked to its inner ZIP by the exact ``scan_sha256``;
* ``*-bridge-cal.csv`` supplies the thermopile scale (ADU/K), the true
  open-circuit transverse thermoelectric scale (ADU/K) and the magnet scale
  (ADU/T);
* ``mount-raw.csv`` supplies the signed lock angle, clamp closure codes and
  every receiver edge with support/ADC/cadence;
* ``tilt-session-relative-field.csv`` checks the same-field joint constraint
  across the tilted positions; ``bench-clock-gates.csv`` corroborates the
  independent clamp/field clocks.

The measured pickup transfer is the sum of the intrinsic transverse (Hall)
response and the commuted thermoelectric EMF.  After subtracting the latter
with the calibration rulers, the field normal to the coupon is
``Bn = Bz*cos(theta) + Bx*sin(theta)``; the three locked tilt positions
jointly constrain the common ``K`` (Omega/T) and ``r = Bx/Bz``.  The
installation polarity track additionally enforces the two-polarity / four
wiring-group / 24-cycle @ 7.8-8.2 Hz receiver-edge evidence and a conservative
``r in [-0.30, 0.30]`` coefficient lower bound.

Verdicts for an independent return follow the work card precedence:
``reject`` (provable non-conformance, e.g. a supported edge below the ADC
floor or a corrected coefficient below the signed gate), ``supplement``
(necessary evidence missing/unsupported or a failed same-field joint
constraint that cannot be replaced by the remaining records), or ``accept``
when the remaining matched evidence fixes the conclusion.
"""

from dataclasses import dataclass
from io import BytesIO, StringIO
from pathlib import Path
import csv
import hashlib
import json
import statistics as stats
import zipfile

import numpy as np

from .native import parse as parse_native
from .units import InputError

# ---------------------------------------------------------------------------
# Work-card constants (the signed rules of 工卡.md)
# ---------------------------------------------------------------------------
HALL_FORMAT = "ohmsection-hall-handover/1"
MOUNTS = ("low", "near", "high", "installed")
TILT_MOUNTS = ("low", "near", "high")
FAST_MOUNT = "installed"

ANGLE_COUNTS_DEG = 0.028          # every inclination count is 0.028 degree
ANGLE_SYSTEM_BOUND_DEG = 0.14   # calibrated angle system bound (5 counts)
REL_MON_PER_CODE = 0.0007       # ratio-change upper bound per monitor count
REL_GATE = 0.004                 # above this the same-field joint constraint is forbidden
BX_RATIO_BOUND = 0.30            # certified frame allows Bx/Bz in [-0.30, 0.30]
LOCK_CODE_MIN = 500              # independent closed original code must exceed 500
EDGE_ADC_FLOOR = 500            # supported edge ADC below this = evidenced not-walked
TIME_MATCH_MS = 2.0              # data / inner-package matching time budget
MIN_MATCHED_CODES = 4           # matched electric+thermal codes per original direction
LAB_K_LOW_GATE = 0.31           # lab value-transfer conservative lower bound (Omega/T)
LAB_WIDTH_GATE = 0.031         # lab narrow bound total width (Omega/T)
MOUNT_K_LOW_GATE = 0.28         # installation polarity coefficient lower bound
FAST_FREQ_RANGE = (7.8, 8.2)    # original fast-switching edge cadence (Hz)
FAST_CYCLES = 24                # cycles per wiring group per field polarity
FAST_GROUPS = 4                  # four physical wiring groups (source slots)
TILT_FREQ_NOM = 3.25            # low-noise tilt table calibrated support (Hz)
TILT_FREQ_RANGE = (3.0, 3.5)
STATION_WINDOW_S = 235.0

# Native recorder calibration carried by every inner hall archive manifest.
DEFAULT_VOLTAGE_MV_PER_ADU = 2.2e-5
DEFAULT_CURRENT_MA_PER_ADU = 6.1e-5

BLOCK_ORDER = ("bridge-1", "bridge-2", "bridge-3", "bridge-4")
# Commutation sign of each recorded wiring block in the auxiliary channel.
BLOCK_COMMUTATION = {"bridge-1": 1, "bridge-2": -1, "bridge-3": -1, "bridge-4": 1}
# mount-raw source_slot -> polarization_block id
SLOT_TO_BLOCK = {0: "bridge-1", 1: "bridge-2", 2: "bridge-3", 3: "bridge-4"}

VERDICT_ACCEPT = "accept"
VERDICT_REJECT = "reject"
VERDICT_SUPPLEMENT = "supplement"
VERDICT_LABELS = {
    VERDICT_ACCEPT: "当次可接",
    VERDICT_REJECT: "确实不符退回",
    VERDICT_SUPPLEMENT: "原证不足待补",
}
USE_LAB = "lab_transfer"
USE_MOUNT = "mount_polarity"
USE_LABELS = {
    USE_LAB: "实验室量值传递窄界签发单",
    USE_MOUNT: "装机原位快换极性单",
}


# ---------------------------------------------------------------------------
# Package loading
# ---------------------------------------------------------------------------
@dataclass
class HallPackage:
    sha256: str
    filename: str
    files: dict
    notice: dict
    source: str = "zip"

    def text(self, name):
        if name not in self.files:
            return None
        return self.files[name].decode("utf-8")

    def csv_rows(self, name):
        text = self.text(name)
        if text is None:
            return None
        return list(csv.DictReader(StringIO(text)))

    def inner_zip(self, mount, polarity):
        name = f"{mount}/{polarity}.zip"
        raw = self.files.get(name)
        if raw is None:
            raise InputError(f"Handover package is missing the inner native package {name}.")
        return raw, parse_native(raw)


def _sha(raw):
    return hashlib.sha256(raw).hexdigest()


def load_hall_bytes(raw, filename="hall-transfer.zip"):
    """Load an outer hall-transfer ZIP into a :class:`HallPackage`."""
    if not isinstance(raw, (bytes, bytearray)) or not raw:
        raise InputError("Choose a hall-transfer outer ZIP (pilot-fixture or receipts-C*.zip).")
    try:
        with zipfile.ZipFile(BytesIO(bytes(raw))) as zf:
            bad = zf.testzip()
            if bad is not None:
                raise InputError(f"The handover ZIP member {bad} failed its CRC check.")
            files = {info.filename: zf.read(info) for info in zf.infolist() if not info.is_dir()}
    except zipfile.BadZipFile as error:
        raise InputError("The uploaded file is not a readable hall-transfer ZIP.") from error
    if "notice.json" not in files:
        raise InputError("The outer handover package needs notice.json and the mount/auxiliary records.")
    try:
        notice = json.loads(files["notice.json"].decode("utf-8"))
    except (UnicodeError, json.JSONDecodeError) as error:
        raise InputError("The handover notice.json is not valid UTF-8 JSON.") from error
    if not isinstance(notice, dict) or notice.get("specimen") is None:
        raise InputError("The handover notice.json does not identify the specimen.")
    return HallPackage(_sha(bytes(raw)), filename, files, notice, "zip")


def load_hall_directory(path):
    """Load an extracted hall package directory (used by local checks/CLI)."""
    root = Path(path)
    if not root.is_dir():
        raise InputError(f"Hall package directory unavailable: {path}")
    files = {}
    for member in ["notice.json", "bench-clock-gates.csv", "cycling-bridge-cal.csv",
                   "settled-bridge-cal.csv", "tilt-session-relative-field.csv"]:
        p = root / member
        if p.exists():
            files[member] = p.read_bytes()
    for mount in MOUNTS:
        for name in ("mount-raw.csv", "thermal-raw.csv", "positive.zip", "negative.zip"):
            p = root / mount / name
            if p.exists():
                files[f"{mount}/{name}"] = p.read_bytes()
    if "notice.json" not in files:
        raise InputError(f"{path} is not a hall-transfer package directory.")
    notice = json.loads(files["notice.json"].decode("utf-8"))
    return HallPackage(_sha(files["notice.json"] + b"|dir|" + str(sorted(files)).encode()),
                       root.name + ".zip", files, notice, "directory")


# ---------------------------------------------------------------------------
# Calibration rulers
# ---------------------------------------------------------------------------
def _linear_fit(x, y):
    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)
    if len(x) < 3 or np.ptp(x) == 0:
        return float(np.mean(y)) if len(y) else 0.0, 0.0, 0.0, 0.0
    design = np.vstack([x, np.ones_like(x)]).T
    coef, *_ = np.linalg.lstsq(design, y, rcond=None)
    resid = y - design @ coef
    sd = float(resid.std(ddof=2)) if len(y) > 2 else 0.0
    sxx = float(((x - x.mean()) ** 2).sum())
    se_slope = sd / np.sqrt(sxx) if sxx > 0 else 0.0
    return float(coef[0]), float(coef[1]), sd, float(se_slope)


def read_bridge_cal(pkg):
    """Fit the three calibration rulers from the settled and cycling bridge CSVs."""
    out = {}
    for kind in ("settled", "cycling"):
        rows = pkg.csv_rows(f"{kind}-bridge-cal.csv")
        if rows is None:
            continue
        d_t, b_t, sd_t, se_t = _linear_fit(
            [float(r["reference_delta_T_K"]) for r in rows],
            [int(r["thermopile_adu"]) - int(r["thermopile_zero_adu"]) for r in rows])
        d_o, b_o, sd_o, se_o = _linear_fit(
            [float(r["reference_delta_T_K"]) for r in rows],
            [int(r["open_source_transverse_adu"]) - int(r["open_source_zero_adu"]) for r in rows])
        d_b, b_b, sd_b, se_b = _linear_fit(
            [float(r["cert_reference_B_T"]) for r in rows],
            [int(r["magnet_probe_adu"]) - int(r["magnet_probe_zero_adu"]) for r in rows])
        out[kind] = {
            "thermopile_adu_per_K": d_t, "thermopile_intercept_adu": b_t,
            "thermopile_residual_sd_adu": sd_t, "thermopile_slope_se": se_t,
            "open_transverse_adu_per_K": d_o, "open_transverse_intercept_adu": b_o,
            "open_residual_sd_adu": sd_o, "open_slope_se": se_o,
            "magnet_adu_per_T": d_b, "magnet_intercept_adu": b_b,
            "magnet_residual_sd_adu": sd_b, "magnet_slope_se": se_b,
            "steps": len(rows),
        }
    if "settled" not in out:
        raise InputError("The settled bridge calibration ruler is required to read the transverse response.")
    return out


# ---------------------------------------------------------------------------
# Mount evidence QC
# ---------------------------------------------------------------------------
def _median(values):
    return float(stats.median(values)) if values else None


def _cadence_hz(times):
    ordered = sorted(float(t) for t in times)
    dts = [b - a for a, b in zip(ordered, ordered[1:]) if 0 < b - a < 1.0]
    if not dts:
        return None
    return 1.0 / stats.median(dts)


def inspect_mount(pkg, mount, cal):
    """Parse angle/lock/edges and the matched electric+thermal transfer chain."""
    mount_rows = pkg.csv_rows(f"{mount}/mount-raw.csv")
    thermal_rows = pkg.csv_rows(f"{mount}/thermal-raw.csv")
    if mount_rows is None:
        raise InputError(f"{mount}/mount-raw.csv is missing from the handover package.")
    if thermal_rows is None:
        # Thermal auxiliary reading may be entirely absent; the caller decides sufficiency.
        thermal_rows = []

    edge_rows = [r for r in mount_rows if r.get("cycle") not in (None, "")]
    expected_cycles = FAST_CYCLES if mount == FAST_MOUNT else 5

    # ---- signed lock angle over the certified (edge) period -----------------
    inc_codes = np.array([int(r["inclination_adc"]) - int(r["inclination_zero_adc"])
                          for r in edge_rows if r.get("inclination_adc") not in (None, "")], dtype=float)
    angle_code_median = float(np.median(inc_codes)) if len(inc_codes) else 0.0
    theta_deg = angle_code_median * ANGLE_COUNTS_DEG
    angle_obs_sd_deg = float(np.std(inc_codes, ddof=1) * ANGLE_COUNTS_DEG) if len(inc_codes) > 2 else 0.0
    clamp_codes = [int(r["clamp_interlock_adc"]) for r in edge_rows
                   if r.get("clamp_interlock_adc") not in (None, "")]
    lock_min_code = min(clamp_codes) if clamp_codes else None
    lock_ok = bool(clamp_codes) and all(code > LOCK_CODE_MIN for code in clamp_codes)

    # ---- receiver edge cells ------------------------------------------------
    cells = {}
    cell_order = []
    grouped = {}
    for r in edge_rows:
        key = (str(r["source_slot"]), str(r["coil_state"]))
        grouped.setdefault(key, []).append(r)
    unsupported_edges = []
    low_adc_edges = []
    cadence_by_cell = {}
    cycles_complete = True
    for (slot, coil), rows in sorted(grouped.items(), key=lambda kv: (int(kv[0][0]), int(kv[0][1]))):
        cycles = sorted(int(r["cycle"]) for r in rows if r.get("cycle") not in (None, ""))
        complete = len(rows) == expected_cycles and cycles == list(range(expected_cycles))
        cycles_complete = cycles_complete and complete
        freq = _cadence_hz(r["clock_s"] for r in rows)
        cadence_by_cell[f"slot{slot}/coil{coil}"] = freq
        for r in rows:
            adc_raw = r.get("edge_latch_adc", "")
            supported = r.get("edge_detector_support") == "1"
            if not supported:
                unsupported_edges.append({
                    "source_slot": int(slot), "coil_state": int(coil), "cycle": int(r["cycle"]),
                    "clock_s": float(r["clock_s"]), "edge_latch_adc": adc_raw or None})
            elif adc_raw not in (None, "") and int(adc_raw) < EDGE_ADC_FLOOR:
                low_adc_edges.append({
                    "source_slot": int(slot), "coil_state": int(coil), "cycle": int(r["cycle"]),
                    "clock_s": float(r["clock_s"]), "edge_latch_adc": int(adc_raw)})
        cell_order.append(f"slot{slot}/coil{coil}")
        cells[f"slot{slot}/coil{coil}"] = {
            "edge_count": len(rows), "cycles_complete": complete,
            "cadence_hz": round(freq, 4) if freq else None,
            "supported": sum(1 for r in rows if r.get("edge_detector_support") == "1"),
            "unsupported": sum(1 for r in rows if r.get("edge_detector_support") != "1"),
            "supported_low_adc_lt_500": sum(
                1 for r in rows if r.get("edge_detector_support") == "1"
                and r.get("edge_latch_adc") not in (None, "") and int(r["edge_latch_adc"]) < EDGE_ADC_FLOOR),
            "edge_adc_min": min((int(r["edge_latch_adc"]) for r in rows
                                 if r.get("edge_latch_adc") not in (None, "")), default=None),
            "edge_adc_max": max((int(r["edge_latch_adc"]) for r in rows
                                 if r.get("edge_latch_adc") not in (None, "")), default=None),
        }

    if mount == FAST_MOUNT:
        cadence_ok = all(f is not None and FAST_FREQ_RANGE[0] <= f <= FAST_FREQ_RANGE[1]
                         for f in cadence_by_cell.values()) and len(cadence_by_cell) == FAST_GROUPS * 2
    else:
        cadence_ok = all(f is not None and TILT_FREQ_RANGE[0] <= f <= TILT_FREQ_RANGE[1]
                         for f in cadence_by_cell.values())

    # ---- thermal index and join with the two inner native packages ----------
    thermal_index = {}
    thermal_supported_rows = 0
    thermal_blank_rows = 0
    for r in thermal_rows:
        thermal_index[(r.get("scan_sha256"), r.get("polarization_block"), int(r["slot"]))] = r
        if r.get("thermal_support") == "1" and r.get("north_minus_south_in_phase_adu") not in (None, ""):
            thermal_supported_rows += 1
        else:
            thermal_blank_rows += 1

    adopted_cal = cal["settled"]
    s_tp = adopted_cal["thermopile_adu_per_K"]
    s_op = adopted_cal["open_transverse_adu_per_K"]
    s_b = adopted_cal["magnet_adu_per_T"]

    polarities = {}
    timing_max_ms = 0.0
    join_missing = 0
    inner_descriptors = {}
    for pol, zip_name, pol_sign in (("positive", "positive.zip", +1), ("negative", "negative.zip", -1)):
        raw_zip, archive = pkg.inner_zip(mount, "positive" if pol == "positive" else "negative")
        zip_sha = archive.sha256
        inner_descriptors[pol] = {"archive_id": archive.id, "sha256": zip_sha,
                                  "filename": f"{mount}/{zip_name}", "visit": archive.visit,
                                  "frequency_hz": archive.bands[0].physical_hz,
                                  "repetitions": archive.repetitions,
                                  "title": archive.title}
        voltage = archive.arrays["voltage_iq"]
        current = archive.arrays["current_iq"]
        vm = archive.recorder.voltage_mv_per_adu or DEFAULT_VOLTAGE_MV_PER_ADU
        im = archive.recorder.current_ma_per_adu or DEFAULT_CURRENT_MA_PER_ADU

        # block -> per-cycle canonical quantities for the original X-drive/Y-pickup wiring
        block_data = {bid: {"z_obs": [], "z_th": [], "matched": 0, "electric": 0,
                            "field_bz": []} for bid in BLOCK_ORDER}
        swapped = []  # bridge-3/4 X-pickup/Y-drive cross check
        for si, source in enumerate(archive.drives):
            bid = source.id
            if bid not in block_data:
                continue
            for rep in range(archive.repetitions):
                # Canonical original bridge orientation: X drive E01(idx0)->E09(idx8);
                # Y (north-minus-south) pickup E05(idx4)-E13(idx12), declared min-first.
                i_x = int(current[0, si, rep, 0, 0]) * im
                v_y = (int(voltage[0, si, rep, 4, 0]) - int(voltage[0, si, rep, 12, 0])) * vm
                if abs(i_x) > 1e-12:
                    block_data[bid]["z_obs"].append(v_y / i_x)
                    block_data[bid]["electric"] += 1
                # swapped wiring cross-check: Y drive at E05, X pickup E01-E09
                i_y = int(current[0, si, rep, 4, 0]) * im
                v_x = (int(voltage[0, si, rep, 0, 0]) - int(voltage[0, si, rep, 8, 0])) * vm
                if abs(i_y) > 1e-12:
                    swapped.append(v_x / i_y)
                trow = thermal_index.get((zip_sha, bid, rep))
                if trow is not None:
                    # timing match thermal scope tick vs native voltage clock
                    try:
                        native_v_clock = float(archive.arrays["clocks_s"][0, si, rep, 0])
                        timing_max_ms = max(timing_max_ms,
                                            abs(float(trow["scope_tick_s"]) - native_v_clock) * 1000.0)
                    except (KeyError, IndexError, ValueError, TypeError):
                        pass
                    if trow.get("field_adu") not in (None, ""):
                        bz = (int(trow["field_adu"]) - int(trow["field_zero_adu"])) / s_b
                        block_data[bid]["field_bz"].append(bz)
                    if (trow.get("thermal_support") == "1"
                            and trow.get("north_minus_south_in_phase_adu") not in (None, "")):
                        t_code = (float(trow["north_minus_south_in_phase_adu"])
                                  - int(trow["thermopile_zero_adu"]))
                        delta_t = t_code / s_tp
                        v_th_mv = delta_t * s_op * vm
                        if abs(i_x) > 1e-12:
                            # Signed canonical correction: both the thermal code and the
                            # canonical current carry the block commutation sign, so the
                            # quotient lands in the orientation-consistent transfer domain.
                            block_data[bid]["z_th"].append(v_th_mv / i_x)
                            block_data[bid]["matched"] += 1
                    else:
                        join_missing += 1
                else:
                    join_missing += 1
        polarities[pol] = {"blocks": block_data, "swapped_z": swapped, "inner": inner_descriptors[pol]}

    # ---- mount-level corrected odd Hall transfer using thermally supported blocks
    usable_blocks = []
    block_summary = {}
    for bid in BLOCK_ORDER[:2]:  # original X-drive / Y-pickup blocks carry the N-S channel
        p = polarities["positive"]["blocks"][bid]
        n = polarities["negative"]["blocks"][bid]
        matched = min(p["matched"], n["matched"])
        electric = min(len(p["z_obs"]), len(n["z_obs"]))
        zobs_p = float(np.mean(p["z_obs"])) if p["z_obs"] else None
        zobs_n = float(np.mean(n["z_obs"])) if n["z_obs"] else None
        zth_p = float(np.mean(p["z_th"])) if p["z_th"] else 0.0
        zth_n = float(np.mean(n["z_th"])) if n["z_th"] else 0.0
        zk_p = (zobs_p - zth_p) if (zobs_p is not None and p["z_th"]) else zobs_p
        zk_n = (zobs_n - zth_n) if (zobs_n is not None and n["z_th"]) else zobs_n
        h_raw = ((zobs_p - zobs_n) / 2.0) if zobs_p is not None and zobs_n is not None else None
        h_th = ((zth_p - zth_n) / 2.0) if (p["z_th"] and n["z_th"]) else 0.0
        h_K = ((zk_p - zk_n) / 2.0) if zk_p is not None and zk_n is not None else None
        bz_abs = None
        bz_vals = [abs(x) for side in ("positive", "negative") for x in polarities[side]["blocks"][bid]["field_bz"]]
        if bz_vals:
            bz_abs = float(np.mean(bz_vals))
        enough = matched >= MIN_MATCHED_CODES and h_K is not None
        block_summary[bid] = {
            "matched_electric_thermal_codes": matched, "electric_cycles": electric,
            "z_obs_positive_ohm": _r(zobs_p), "z_obs_negative_ohm": _r(zobs_n),
            "z_therm_positive_ohm": _r(zth_p), "z_therm_negative_ohm": _r(zth_n),
            "h_raw_odd_ohm": _r(h_raw), "h_thermoelectric_odd_ohm": _r(h_th),
            "h_corrected_odd_ohm": _r(h_K), "bz_abs_t": _r(bz_abs, 6),
            "sufficient_pair": enough,
        }
        if enough:
            usable_blocks.append(bid)

    # Aggregate the usable original-direction blocks (equal weight; the card allows
    # signing the authorized range when only one sufficient pair remains).
    h_K_values = [block_summary[b]["h_corrected_odd_ohm"] for b in usable_blocks]
    h_raw_values = [block_summary[b]["h_raw_odd_ohm"] for b in usable_blocks]
    h_th_values = [block_summary[b]["h_thermoelectric_odd_ohm"] for b in usable_blocks]
    bz_values = [block_summary[b]["bz_abs_t"] for b in usable_blocks if block_summary[b]["bz_abs_t"]]
    h_K = float(np.mean(h_K_values)) if h_K_values else None
    h_K_scatter = float(np.std(h_K_values, ddof=1)) if len(h_K_values) > 1 else 0.0
    h_raw = float(np.mean(h_raw_values)) if h_raw_values else None
    h_th = float(np.mean(h_th_values)) if h_th_values else None
    bz0 = float(np.mean(bz_values)) if bz_values else None

    # swapped-wiring reciprocity cross-check (bridge-3/4 vs bridge-1/2 scale consistency)
    swap_values = []
    for pol in ("positive", "negative"):
        swap_values.extend(polarities[pol]["swapped_z"])
    swap_mean = float(np.mean(swap_values)) if swap_values else None

    return {
        "mount": mount,
        "angle_deg": _r(theta_deg, 4), "angle_code_median": angle_code_median,
        "angle_observation_sd_deg": _r(angle_obs_sd_deg, 4),
        "angle_system_bound_deg": ANGLE_SYSTEM_BOUND_DEG,
        "lock_min_code": lock_min_code, "lock_ok": lock_ok,
        "edge_rows": len(edge_rows), "cells": cells,
        "cycles_complete": cycles_complete, "cadence_hz_by_cell": {k: round(v, 4) if v else None for k, v in cadence_by_cell.items()},
        "cadence_ok": cadence_ok,
        "unsupported_edges": unsupported_edges, "low_adc_edges": low_adc_edges,
        "edge_status": ("reject_low_adc" if low_adc_edges else
                        "missing_support" if unsupported_edges else "complete"),
        "thermal_rows": len(thermal_rows),
        "thermal_supported_rows": thermal_supported_rows,
        "thermal_blank_or_unsupported_rows": thermal_blank_rows,
        "timing_max_abs_dt_ms": round(timing_max_ms, 3),
        "timing_within_2ms": timing_max_ms <= TIME_MATCH_MS + 1e-9,
        "join_missing_rows": join_missing,
        "inner_archives": inner_descriptors,
        "block_transfers": block_summary,
        "usable_blocks": usable_blocks,
        "h_raw_odd_ohm": _r(h_raw, 6),
        "h_thermoelectric_odd_ohm": _r(h_th, 6),
        "h_corrected_odd_ohm": _r(h_K, 6),
        "h_corrected_block_scatter_ohm": _r(h_K_scatter, 6),
        "bz_abs_t": _r(bz0, 6),
        "swapped_wiring_mean_z_ohm": _r(swap_mean, 5),
        "frequency_hz": inner_descriptors["positive"]["frequency_hz"] if inner_descriptors else None,
    }


def _r(value, places=6):
    if value is None:
        return None
    try:
        return round(float(value), places)
    except (TypeError, ValueError):
        return None


# ---------------------------------------------------------------------------
# Same-field monitor and clock gates
# ---------------------------------------------------------------------------
def inspect_same_field(pkg):
    rows = pkg.csv_rows("tilt-session-relative-field.csv")
    if rows is None:
        return {"available": False, "rows": [], "max_code_deviation": None,
                "ratio_change_bound": None, "joint_constraint_allowed": False,
                "reason": "tilt-session-relative-field.csv is absent"}
    entries = []
    for r in rows:
        entries.append({"session": r.get("session"), "mount": r.get("mount"),
                        "trial": r.get("trial"),
                        "relative_monitor_adu": int(r["relative_transverse_monitor_adu"]),
                        "radius_guard_online": r.get("radius_guard_online")})
    tilt_entries = [e for e in entries if e["mount"] in TILT_MOUNTS]
    codes = [e["relative_monitor_adu"] for e in tilt_entries]
    guard_ok = all(str(e["radius_guard_online"]) == "1" for e in tilt_entries)
    dev = max(codes) - min(codes) if len(codes) >= 2 else 0
    ratio_bound = dev * REL_MON_PER_CODE
    allowed = guard_ok and ratio_bound <= REL_GATE and len(tilt_entries) >= 2
    reason = None if allowed else (
        "radius guard offline" if not guard_ok else
        f"relative monitor deviation {dev} codes gives ratio bound {ratio_bound:.5f} > {REL_GATE}")
    return {"available": True, "rows": entries, "tilt_codes": codes,
            "max_code_deviation": dev, "ratio_change_bound": round(ratio_bound, 6),
            "gate": REL_GATE, "per_code_ratio_bound": REL_MON_PER_CODE,
            "guard_online": guard_ok, "joint_constraint_allowed": allowed, "reason": reason}


def inspect_clock_gates(pkg):
    rows = pkg.csv_rows("bench-clock-gates.csv")
    if rows is None:
        return {"available": False, "events": []}
    events = [{"event": r["event"], "origin": r["origin"], "clock_s": float(r["clock_s"]),
               "guard_adc": int(r["guard_adc"]), "settled": r["settled"] == "1"} for r in rows]
    settled = [e for e in events if e["settled"]]
    required = {"move_clamp_ready": 2, "field_opposite_valid": 2}
    counts = {}
    for e in settled:
        counts[e["event"]] = counts.get(e["event"], 0) + 1
    corroborated = all(counts.get(name, 0) >= need for name, need in required.items())
    span = (max(e["clock_s"] for e in events) - min(e["clock_s"] for e in events)) if events else 0.0
    return {"available": True, "events": events, "settled_count": len(settled),
            "independent_clock_corroboration": corroborated, "clock_span_s": round(span, 3)}


# ---------------------------------------------------------------------------
# Coefficient inference and conservative bounds
# ---------------------------------------------------------------------------
def _project_fit(sessions, mounts):
    """Fit h_K = K*B0*(cos theta + r sin theta) over the given mounts."""
    th, hh, bb = [], [], []
    used = []
    for m in mounts:
        s = sessions.get(m)
        if s is None or s.get("h_corrected_odd_ohm") is None or s.get("bz_abs_t") is None:
            continue
        th.append(np.radians(s["angle_deg"]))
        hh.append(s["h_corrected_odd_ohm"])
        bb.append(s["bz_abs_t"])
        used.append(m)
    if len(th) < 2:
        return None
    th = np.array(th); hh = np.array(hh); bb = np.array(bb)
    design = np.column_stack([bb * np.cos(th), bb * np.sin(th)])
    coef, *_ = np.linalg.lstsq(design, hh, rcond=None)
    k = float(coef[0])
    r = float(coef[1] / coef[0]) if abs(coef[0]) > 1e-12 else 0.0
    pred = design @ coef
    resid = hh - pred
    sigma = float(np.sqrt((resid ** 2).sum() / max(1, len(hh) - 2))) if len(hh) > 2 else float(np.std(resid))
    return {"K_omega_per_t": k, "r_bx_over_bz": r, "residual_sd_ohm": sigma,
            "residuals_ohm": [round(float(x), 7) for x in resid], "mounts_used": used,
            "points": len(th)}


def _angle_envelope_k(sessions, mounts, k0, r0):
    """Worst-case K shift when the calibrated angle system bound (+-0.14 deg) is applied."""
    base = []
    for signs in ([1, 1, 1], [-1, -1, -1], [1, -1, 1], [-1, 1, -1]):
        off = {m: np.radians(ANGLE_SYSTEM_BOUND_DEG * sg) for m, sg in zip(mounts, signs)}
        th = np.array([np.radians(sessions[m]["angle_deg"]) + off[m] for m in mounts])
        hh = np.array([sessions[m]["h_corrected_odd_ohm"] for m in mounts])
        bb = np.array([sessions[m]["bz_abs_t"] for m in mounts])
        design = np.column_stack([bb * np.cos(th), bb * np.sin(th)])
        coef, *_ = np.linalg.lstsq(design, hh, rcond=None)
        base.append(abs(float(coef[0]) - k0))
    return max(base, default=0.0)


def coefficient_report(sessions, same_field, cal):
    lab_fit = _project_fit(sessions, TILT_MOUNTS)
    all_fit = _project_fit(sessions, MOUNTS)

    # conservative lab interval around the joint tilt fit
    lab_bounds = None
    if lab_fit is not None and same_field["joint_constraint_allowed"]:
        k0 = lab_fit["K_omega_per_t"]
        d_angle = _angle_envelope_k(sessions, lab_fit["mounts_used"], k0, lab_fit["r_bx_over_bz"])
        cs = cal["settled"]
        ruler_rel = float(np.sqrt(
            (cs["thermopile_slope_se"] / cs["thermopile_adu_per_K"]) ** 2
            + (cs["open_slope_se"] / cs["open_transverse_adu_per_K"]) ** 2
            + (cs["magnet_slope_se"] / cs["magnet_adu_per_T"]) ** 2))
        scatter_margin = max((sessions[m]["h_corrected_block_scatter_ohm"] or 0.0)
                             for m in lab_fit["mounts_used"]) / max(0.05, np.mean([
                                 sessions[m]["bz_abs_t"] or 0.24 for m in lab_fit["mounts_used"]]))
        fit_margin = lab_fit["residual_sd_ohm"] / max(0.05, np.mean([
            sessions[m]["bz_abs_t"] or 0.24 for m in lab_fit["mounts_used"]]))
        half = d_angle + 3.0 * ruler_rel * k0 + 3.0 * fit_margin + 2.0 * scatter_margin
        lab_bounds = {"k_low": round(k0 - half, 4), "k_high": round(k0 + half, 4),
                      "width": round(2 * half, 4), "half_width": round(half, 4),
                      "components": {"angle_system_envelope": round(d_angle, 5),
                                    "ruler_relative_1sigma": round(ruler_rel, 5),
                                    "fit_residual_margin": round(fit_margin, 5),
                                    "block_scatter_margin": round(scatter_margin, 5)}}

    # Installed standalone conservative range over the certified Bx/Bz frame
    inst = sessions.get(FAST_MOUNT)
    mount_bounds = None
    if inst is not None and inst.get("h_corrected_odd_ohm") is not None and inst.get("bz_abs_t"):
        theta0 = np.radians(inst["angle_deg"])
        h0 = inst["h_corrected_odd_ohm"]
        dh = max(inst.get("h_corrected_block_scatter_ohm") or 0.0,
                 3 * 0.0, 0.0)  # block scatter between usable groups
        # correction/calibration margin on h (~1% of the thermoelectric odd term + scatter)
        h_margin = dh + 0.01 * abs(inst.get("h_thermoelectric_odd_ohm") or 0.0) + 0.0005
        k_min = np.inf
        k_max = -np.inf
        for dth in (-np.radians(ANGLE_SYSTEM_BOUND_DEG), 0.0, np.radians(ANGLE_SYSTEM_BOUND_DEG)):
            t = theta0 + dth
            for r in (-BX_RATIO_BOUND, 0.0, BX_RATIO_BOUND,
                      (all_fit["r_bx_over_bz"] if all_fit else 0.22)):
                bn = inst["bz_abs_t"] * (np.cos(t) + r * np.sin(t))
                if bn <= 0:
                    continue
                k_min = min(k_min, (h0 - h_margin) / bn)
                k_max = max(k_max, (h0 + h_margin) / bn)
        mount_bounds = {"k_low": round(float(k_min), 4), "k_high": round(float(k_max), 4),
                        "width": round(float(k_max - k_min), 4),
                        "r_frame": [-BX_RATIO_BOUND, BX_RATIO_BOUND],
                        "angle_system_bound_deg": ANGLE_SYSTEM_BOUND_DEG,
                        "h_corrected_ohm": h0, "h_margin_ohm": round(h_margin, 6)}
    return {"lab_joint_fit": lab_fit, "all_mounts_fit": all_fit,
            "lab_conservative": lab_bounds, "mount_conservative": mount_bounds}


# ---------------------------------------------------------------------------
# Certificate eligibility and receipt verdict
# ---------------------------------------------------------------------------
def _native(value):
    """Recursively convert numpy scalars/arrays to JSON-native Python values."""
    if isinstance(value, dict):
        return {str(k): _native(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_native(v) for v in value]
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, np.ndarray):
        return value.tolist()
    return value


def _lab_track(sessions, same_field, coeff, pkg):
    tilt = [sessions[m] for m in TILT_MOUNTS]
    lock_ok = all(s["lock_ok"] for s in tilt)
    angles_known = all(s["angle_code_median"] != 0 for s in tilt)
    # The card lets remaining valid records fix the conclusion: at least two locked
    # tilt positions with a sufficient matched electric+thermal block are enough to
    # determine the common K and Bx/Bz projection (two unknowns, two angles).
    tilt_sufficient = [m for m, s in zip(TILT_MOUNTS, tilt)
                       if any(b["sufficient_pair"] for b in s["block_transfers"].values())]
    matched = len(tilt_sufficient) >= 2
    timing_ok = all(s["timing_within_2ms"] for s in tilt)
    thermal_present = len([s for s in tilt if s["thermal_supported_rows"] > 0]) >= 2
    fit = coeff["lab_joint_fit"]
    bounds = coeff["lab_conservative"]
    gates = {
        "locked_angles": lock_ok and angles_known,
        "same_field_joint_check": same_field["joint_constraint_allowed"],
        "at_least_two_tilt_sessions_with_matched_codes": matched,
        "timing_within_2ms": timing_ok,
        "independent_thermal_reading": thermal_present,
        "narrow_bound_lower_ge_0_31": bool(bounds and bounds["k_low"] >= LAB_K_LOW_GATE),
        "narrow_bound_width_le_0_031": bool(bounds and bounds["width"] <= LAB_WIDTH_GATE),
    }
    eligible = all(gates.values())
    used_mounts = (fit or {}).get("mounts_used", tilt_sufficient)
    spans = []
    for m in used_mounts:
        rows = pkg.csv_rows(f"{m}/thermal-raw.csv") or []
        ticks = [float(r["scope_tick_s"]) for r in rows if r.get("scope_tick_s")]
        if ticks:
            spans.append(max(ticks) - min(ticks))
    return {"use": USE_LAB, "label": USE_LABELS[USE_LAB], "eligible": eligible, "gates": gates,
            "coefficient_range_omega_t": [bounds["k_low"], bounds["k_high"]] if bounds else None,
            "point_k_omega_t": round(fit["K_omega_per_t"], 4) if fit else None,
            "fitted_r_bx_bz": round(fit["r_bx_over_bz"], 4) if fit else None,
            "mounts_used": used_mounts, "tilt_sufficient_sessions": tilt_sufficient,
            "acquisition_span_s": round(max(spans), 3) if spans else None,
            "timing_max_dt_ms": max((sessions[m]["timing_max_abs_dt_ms"] for m in used_mounts), default=0.0)}


def _mount_track(sessions, coeff):
    s = sessions[FAST_MOUNT]
    edge_gates = {
        "two_field_polarities": len(s["inner_archives"]) == 2,
        "four_groups_times_24_cycles": s["cycles_complete"]
            and len(s["cells"]) == FAST_GROUPS * 2
            and all(c["edge_count"] == FAST_CYCLES for c in s["cells"].values()),
        "all_receiver_edges_supported": not s["unsupported_edges"],
        "no_supported_edge_below_adc_floor": not s["low_adc_edges"],
        "cadence_7_8_to_8_2_hz": s["cadence_ok"],
        "clamp_locked_above_500": s["lock_ok"],
        "timing_within_2ms": s["timing_within_2ms"],
        "matched_electric_thermal_codes": any(
            b["sufficient_pair"] and b["matched_electric_thermal_codes"] >= FAST_CYCLES
            for b in s["block_transfers"].values()),
    }
    bounds = coeff["mount_conservative"]
    coeff_gate = bool(bounds and bounds["k_low"] >= MOUNT_K_LOW_GATE)
    gates = dict(edge_gates)
    gates["intrinsic_coefficient_lower_ge_0_28"] = coeff_gate
    eligible = all(gates.values())
    return {"use": USE_MOUNT, "label": USE_LABELS[USE_MOUNT], "eligible": eligible, "gates": gates,
            "coefficient_range_omega_t": [bounds["k_low"], bounds["k_high"]] if bounds else None,
            "point_k_omega_t": s.get("h_corrected_odd_ohm") and coeff["all_mounts_fit"]
                and round(coeff["all_mounts_fit"]["K_omega_per_t"], 4),
            "installed_angle_deg": s["angle_deg"],
            "acquisition_span_s": None,  # filled by caller from timestamps
            "timing_max_dt_ms": s["timing_max_abs_dt_ms"],
            "edge_status": s["edge_status"],
            "unsupported_edges": s["unsupported_edges"], "low_adc_edges": s["low_adc_edges"]}


def _receipt_verdict(report, signed_use=None):
    """Three-way acceptance decision for an independent return package.

    Precedence follows the work card: provable non-conformance (reject) beats
    missing evidence (supplement); otherwise the remaining matched records must
    fix the signed conclusion (accept).
    """
    sessions = report["sessions"]
    sf = report["same_field"]
    reasons = []
    reject_findings = []
    supplement_findings = []

    inst = sessions[FAST_MOUNT]
    tilt = [sessions[m] for m in TILT_MOUNTS]

    # 1) Receiver edge evidence at the fast install reception (card line 15).
    if inst["low_adc_edges"]:
        e = inst["low_adc_edges"][0]
        reject_findings.append(
            f"installed receiver edge slot{e['source_slot']}/coil{e['coil_state']} "
            f"cycle{e['cycle']} is supported with latch ADC {e['edge_latch_adc']} (<500): "
            "evidenced open/close not walked -> 退件")
    if inst["unsupported_edges"]:
        e = inst["unsupported_edges"][0]
        supplement_findings.append(
            f"installed receiver edge slot{e['source_slot']}/coil{e['coil_state']} "
            f"cycle{e['cycle']} has no detector support at a necessary position -> 待补")
    if not inst["cycles_complete"]:
        supplement_findings.append("installed 2-polarity x 4-group x 24-cycle edge schedule is incomplete")
    if not inst["cadence_ok"]:
        reject_findings.append("installed fast-switch edge cadence leaves the 7.8-8.2 Hz original band")

    # 2) Coefficient conformance under the thermoelectric-corrected chain.
    lab = report["certificates"][USE_LAB]
    mount = report["certificates"][USE_MOUNT]
    bad_k_lab = (lab["coefficient_range_omega_t"] is not None
                 and lab["coefficient_range_omega_t"][0] < LAB_K_LOW_GATE)
    bad_k_mount = (mount["coefficient_range_omega_t"] is not None
                   and mount["coefficient_range_omega_t"][0] < MOUNT_K_LOW_GATE)
    if bad_k_lab or bad_k_mount:
        lo = min(x[0] for x in (lab["coefficient_range_omega_t"], mount["coefficient_range_omega_t"]) if x)
        reject_findings.append(
            f"thermoelectric-corrected intrinsic transverse coefficient conservative lower bound "
            f"{lo:.3f} Omega/T is below the signed gates (lab {LAB_K_LOW_GATE}, mount {MOUNT_K_LOW_GATE})")

    # 3) Thermal / Delta-T evidence sufficiency for the correction.  A missing
    #    auxiliary channel in one redundant session is non-blocking when the
    #    remaining matched records still fix the conclusion (card: 缺辅助读数但
    #    剩余有效实证足以决定时仍须给确定结论).
    def has_sufficient_block(s):
        return any(b["sufficient_pair"] for b in s["block_transfers"].values())

    evidence_gaps = []
    tilt_ok_sessions = [m for m, s in zip(TILT_MOUNTS, tilt) if has_sufficient_block(s)]
    tilt_missing_sessions = [m for m, s in zip(TILT_MOUNTS, tilt) if not has_sufficient_block(s)]
    inst_sufficient = has_sufficient_block(inst)
    if tilt_missing_sessions:
        evidence_gaps.append(f"tilt session(s) without sufficient matched thermal codes: {tilt_missing_sessions}")
    sparse_blocks = [m for m, s in sessions.items()
                     if len([b for b in s["block_transfers"].values() if b["sufficient_pair"]]) == 1]
    if sparse_blocks:
        evidence_gaps.append(f"only one sufficient wiring block retained at: {sparse_blocks} (single-pair authorized range)")

    if not inst_sufficient:
        supplement_findings.append(
            "installed independent north-minus-south thermal readings lack a matched supported "
            "block (>=4 electric+thermal codes); the run's thermoelectric EMF cannot be subtracted "
            "and the 0.28 Omega/T polarity bound is not fixed")
    if len(tilt_ok_sessions) < 2:
        supplement_findings.append(
            f"only {len(tilt_ok_sessions)} tilt position(s) retain sufficient matched codes "
            f"({tilt_ok_sessions}); the multi-angle field constraint for the narrow value-transfer "
            "bound cannot be established from the remaining records")

    # 4) Same-field joint constraint gate (card line 14).
    if not sf["joint_constraint_allowed"]:
        supplement_findings.append(
            f"tilt-session relative transverse monitor fails the same-field gate "
            f"({sf.get('reason')}); the joint multi-tilt field constraint may not be used")

    # 5) Timing / linkage integrity.
    for m, s in sessions.items():
        if not s["timing_within_2ms"]:
            supplement_findings.append(f"{m}: record-to-original time match exceeds {TIME_MATCH_MS} ms")
        if any(not a for a in [s["inner_archives"]["positive"]["sha256"],
                              s["inner_archives"]["negative"]["sha256"]]):
            supplement_findings.append(f"{m}: inner native original identity missing")

    if reject_findings:
        verdict = VERDICT_REJECT
    elif supplement_findings:
        verdict = VERDICT_SUPPLEMENT
    else:
        verdict = VERDICT_ACCEPT

    # Signed-use specific note: when the original sheet signed one track, report that track gate.
    signed_gate = None
    if signed_use in (USE_LAB, USE_MOUNT):
        track = report["certificates"][signed_use]
        signed_gate = {"use": signed_use, "eligible": track["eligible"], "gates": track["gates"]}
        if verdict == VERDICT_ACCEPT and not track["eligible"]:
            # The holistic pipeline found no hard defect but the signed track's own gates fail:
            # classify against the signed usage as insufficient unless a hard reject exists.
            failed = [k for k, ok in track["gates"].items() if not ok]
            if not reject_findings:
                verdict = VERDICT_SUPPLEMENT
                supplement_findings.append(
                    f"against the signed {USE_LABELS[signed_use]}, failed gates: {failed}")

    return {"verdict": verdict, "verdict_label": VERDICT_LABELS[verdict],
            "reject_findings": reject_findings, "supplement_findings": supplement_findings,
            "evidence_gaps": evidence_gaps,
            "acceptance_basis": ("remaining matched electric+thermal records fix the corrected "
                                "coefficient and all reception/lock/same-field rules pass"),
            "signed_use_gate": signed_gate}


def evaluate_package(pkg, signed_use=None):
    """Run the complete handover analysis for a loaded :class:`HallPackage`."""
    cal = read_bridge_cal(pkg)
    same_field = inspect_same_field(pkg)
    clock_gates = inspect_clock_gates(pkg)
    sessions = {m: inspect_mount(pkg, m, cal) for m in MOUNTS}

    coeff = coefficient_report(sessions, same_field, cal)

    lab = _lab_track(sessions, same_field, coeff, pkg)
    mount = _mount_track(sessions, coeff)
    # installed acquisition span
    inst_rows = pkg.csv_rows(f"{FAST_MOUNT}/thermal-raw.csv") or []
    ticks = [float(r["scope_tick_s"]) for r in inst_rows if r.get("scope_tick_s")]
    mount["acquisition_span_s"] = round(max(ticks) - min(ticks), 3) if ticks else None

    notice = pkg.notice
    station_window = float(notice.get("fixture_clock_seconds", STATION_WINDOW_S) or STATION_WINDOW_S)

    # Automatic issuance recommendation for the current-shift package:
    # both tracks are computed; the narrow traceable bound is the primary handover
    # certificate when its strict gates pass; otherwise the polarity sheet.
    if signed_use in (USE_LAB, USE_MOUNT):
        selected = signed_use if (lab if signed_use == USE_LAB else mount)["eligible"] else None
    else:
        if lab["eligible"]:
            selected = USE_LAB
        elif mount["eligible"]:
            selected = USE_MOUNT
        else:
            selected = None

    # The other use's remaining key evidence gap for the selected issuance.
    other_gap = _other_use_gap(selected, lab, mount, same_field, sessions)

    report = {
        "format": HALL_FORMAT,
        "package": {"sha256": pkg.sha256, "filename": pkg.filename, "source": pkg.source,
                    "notice": notice, "station_window_s": station_window},
        "calibration": cal,
        "same_field": same_field,
        "clock_gates": clock_gates,
        "sessions": sessions,
        "coefficient": coeff,
        "certificates": {USE_LAB: lab, USE_MOUNT: mount},
        "selected_issuance": selected,
        "selected_label": USE_LABELS.get(selected) if selected else None,
        "other_use_evidence_gap": other_gap,
        "rules": {"angle_counts_deg": ANGLE_COUNTS_DEG, "angle_system_bound_deg": ANGLE_SYSTEM_BOUND_DEG,
                  "rel_mon_per_code": REL_MON_PER_CODE, "rel_gate": REL_GATE,
                  "bx_ratio_bound": BX_RATIO_BOUND, "lock_code_min": LOCK_CODE_MIN,
                  "edge_adc_floor": EDGE_ADC_FLOOR, "time_match_ms": TIME_MATCH_MS,
                  "min_matched_codes": MIN_MATCHED_CODES,
                  "lab_k_low_gate": LAB_K_LOW_GATE, "lab_width_gate": LAB_WIDTH_GATE,
                  "mount_k_low_gate": MOUNT_K_LOW_GATE,
                  "fast_freq_range_hz": list(FAST_FREQ_RANGE), "fast_cycles": FAST_CYCLES,
                  "fast_groups": FAST_GROUPS, "station_window_s": STATION_WINDOW_S},
    }
    report["receipt_verdict"] = _receipt_verdict(report, signed_use)
    return _native(report)


def _other_use_gap(selected, lab, mount, same_field, sessions):
    """State what key evidence the non-selected track still lacks for this package."""
    if selected == USE_LAB:
        if not mount["eligible"]:
            failed = [k for k, ok in mount["gates"].items() if not ok]
            return {"other_use": USE_MOUNT, "other_label": USE_LABELS[USE_MOUNT],
                    "missing_or_failed_gates": failed,
                    "detail": "The polarity sheet cannot be signed until the fast reception/cadence "
                              "or coefficient gates below are evidenced."}
        return {"other_use": USE_MOUNT, "other_label": USE_LABELS[USE_MOUNT],
                "missing_or_failed_gates": [],
                "detail": "The install polarity evidence is also complete in this package; the lab "
                          "narrow-bound issuance does not by itself authorize fast in-situ switching "
                          "(the polarity rights require the measured 7.8-8.2 Hz receiver edges)."}
    if selected == USE_MOUNT:
        if not lab["eligible"]:
            failed = [k for k, ok in lab["gates"].items() if not ok]
            return {"other_use": USE_LAB, "other_label": USE_LABELS[USE_LAB],
                    "missing_or_failed_gates": failed,
                    "detail": "The narrow value-transfer bound cannot be issued from the remaining "
                              "tilt/same-field/thermal evidence."}
        return {"other_use": USE_LAB, "other_label": USE_LABELS[USE_LAB],
                "missing_or_failed_gates": [],
                "detail": "The corrected three-tilt narrow bound is also computable; the polarity "
                          "issuance does not itself carry the lab traceability narrow-bound rights."}
    return {"other_use": None, "detail": "Neither certificate track passes all gates for this package."}


def evaluate_bytes(raw, filename="hall-transfer.zip", signed_use=None):
    return evaluate_package(load_hall_bytes(raw, filename), signed_use)


def evaluate_directory(path, signed_use=None):
    return evaluate_package(load_hall_directory(path), signed_use)
