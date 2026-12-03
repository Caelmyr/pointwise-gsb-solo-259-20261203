"""Quantify physical phase authority from the actual acquisition clocks and repetitions."""

from dataclasses import dataclass

import numpy as np

from .electrical import Acquisition
from .fem import complex_parts, from_parts
from .units import InputError, real


@dataclass(frozen=True)
class PhaseClock:
    frequency: float
    uncertainty: float
    delay: np.ndarray
    accepted: np.ndarray

    @property
    def phase(self):
        return 2*np.pi*self.frequency*self.delay

    @property
    def sigma_degrees(self):
        return 360*self.frequency*self.uncertainty

    def wrap(self,rad):
        return np.angle(np.exp(1j*rad))

    @property
    def supported_uncertainty(self):
        return np.rad2deg(self.wrap(self.phase[self.accepted]))

    def circular_range(self):
        accepted=self.phase[self.accepted]
        if not len(accepted):
            return None
        center=np.angle(np.exp(1j*accepted).mean())
        conservative=self.wrap(accepted-center)
        return {'circular_center_deg':float(np.rad2deg(center)),
                'phase_span_about_center_deg':np.rad2deg([conservative.min(),conservative.max()]).tolist(),
                'three_sigma_readout_phase_deg':3*self.sigma_degrees}


def _pair_clock(archive,band,shot,row,clocks):
    arrays=archive.arrays
    source=archive.drives[shot]
    chosen=np.asarray(row.repeats)
    first,second=row.pickup
    volts=from_parts(arrays['voltage_iq'][band,shot,chosen])*archive.recorder.voltage_mv_per_adu
    native=(volts[:,first]-volts[:,second])/row.measured_currents
    normalized=native*np.exp(-1j*clocks.phase[chosen])
    reference=np.mean(normalized)
    scale=max(abs(reference),1e-14)
    clocks_only=(native-normalized)
    differences=float(np.linalg.norm(reference-row.estimate))
    naive_issue=float(abs(native.mean()-reference)/scale)
    coherent=np.angle(np.exp(1j*np.angle(normalized/reference))) if abs(reference)>1e-14 else np.zeros(len(chosen))
    slope_deg=float(np.rad2deg(np.sqrt(np.mean(coherent**2))))
    residual=np.std(abs(reference-normalized),ddof=1) if len(normalized)>1 else 0.
    return {'source':source.id,'pickup_index':list(row.pickup),
            'native_uncorrected_IQ_ohms':complex_parts(native.mean()).tolist(),
            'reconstructed_common_epoch_IQ_ohms':complex_parts(reference).tolist(),
            'applied_clock_rotation_IQ_difference_ohms':complex_parts(clocks_only.mean()).tolist(),
            'normalized_magnitude_bias_without_delay_read':naive_issue,
            'independent_post_alignment_repeat_phase_rms_deg':slope_deg,
            'uncorrected_clock_mean_difference_deg':float(np.degrees(np.angle(native.mean()*np.conj(reference)))),
            'residual_relative_amplitude_variation':float(residual/scale),
            'normal_transfer_recalculation_difference_ohms':differences,
            'readout_phase_sigma_deg':clocks.sigma_degrees,'physically_present_repeats':chosen.tolist()}


def timing_qualification(archive,band,shot,phase_bound=2.5):
    policy=real(phase_bound,'Electrical phase standard deviation limit in degrees',.01,120.)
    capture=Acquisition(archive)
    scope=capture.repetitions(band,shot)
    freq=archive.bands[band].physical_hz
    delay=scope.clock[:,0]-scope.clock[:,1]
    clocks=PhaseClock(freq,archive.recorder.reference_sigma_s,delay,scope.accepted)
    original=capture.rows(band,shot)
    compare=[_pair_clock(archive,band,shot,row,clocks) for row in original]
    acceptable=all(max(row['independent_post_alignment_repeat_phase_rms_deg'],clocks.sigma_degrees)<=policy for row in compare)
    base={
        'actual_band':archive.bands[band].public(),'actual_current_source':archive.drives[shot].public(),
        'scope_requirement_deg':policy,'physical_clock_uncertainty_s':clocks.uncertainty,
        'std_phase_due_to_clock_uncertainty_deg':clocks.sigma_degrees,
        'physically_captured_delay_range_s':[float(delay.min()),float(delay.max())],
        'qualification':'insufficient jointly supported currents and voltages' if not compare else
                        'phase reliable in captured current scope' if acceptable else 'phase exceeds selected measurement tolerance',
        'matched_phase_pickup_count':len(compare),'physical_pairs':compare,'circular_clock_rotation':clocks.circular_range(),
        'repeats':[{'index':i,'voltage_clock_s':float(timing[0]),'current_clock_s':float(timing[1]),
                     'native_time_offset_s':float(delay[i]),'phase_correction_deg':float(np.rad2deg(clocks.wrap(clocks.phase[i]))),
                     'physically_supported':bool(scope.accepted[i]),'reason_withheld':scope.reason[i]}
                    for i,timing in enumerate(scope.clock)],
    }
    if compare:
        base['worst_observed_post_alignment_phase_deg']=max(row['independent_post_alignment_repeat_phase_rms_deg'] for row in compare)
        base['largest_shift_from_using_uncorrected_voltage_deg']=max(abs(row['uncorrected_clock_mean_difference_deg']) for row in compare)
    return base


def series_timing_archive(archive,shot,pickup):
    a,b=pickup
    out=[]
    for band,meta in enumerate(archive.bands):
        try:
            log=timing_qualification(archive,band,shot)
        except InputError as error:
            out.append({'frequency':meta.public(),'status':str(error)})
            continue
        found=next((row for row in log['physical_pairs'] if row['pickup_index'] in ([a,b],[b,a])),None)
        if found is None:
            status={'frequency':meta.public(),'status':'No physically supported pickup in this band.'}
        else:
            status={'frequency':meta.public(),'status':log['qualification'],'observation':found}
        out.append(status)
    return {'source':archive.drives[shot].id,'pair':[archive.electrodes[a],archive.electrodes[b]],
            'actual_phase_authority_by_band':out}
