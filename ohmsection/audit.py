"""Electrical repeat audits using recorded clocks and untouched probe observations."""

from collections import defaultdict
from dataclasses import dataclass

import numpy as np
from scipy.linalg import null_space
from scipy.stats import t as student_t

from .electrical import Acquisition, canonical, reciprocal_groups
from .fem import complex_parts, from_parts
from .units import InputError, integral, real


@dataclass(frozen=True)
class Ramp:
    slope: float
    intercept: float
    slope_error: float
    chi_square: float
    degrees_of_freedom: int
    leave_out_rms: float

    @classmethod
    def fit(cls,at,values,noise):
        x=np.asarray(at,float)
        y=np.asarray(values,float)
        amount=len(x)
        if amount<4 or np.ptp(x)<1e-8:
            return None
        shift=x.mean()
        source=np.column_stack((np.ones(len(x)),x-shift))
        work=source/noise[:,None]
        info=work.T@work
        inverse=np.linalg.pinv(info,hermitian=True)
        coefficient=inverse@(work.T@(y/noise))
        diff=y-source@coefficient
        df=amount-2
        chi=float(np.sum((diff/noise)**2))
        slope_error=float(np.sqrt(inverse[1,1]*max(1.,chi/max(df,1))))
        influence=(work@inverse*work).sum(axis=1)
        projected=diff/np.maximum(1-influence,.01)
        return cls(float(coefficient[1]),float(coefficient[0]-coefficient[1]*shift),slope_error,
                   chi,df,float(np.sqrt(np.mean(projected**2))))

    def public(self):
        likelihood=2*student_t.sf(abs(self.slope)/max(self.slope_error,1e-20),self.degrees_of_freedom)
        return {'slope_per_second':self.slope,'intercept_at_first_analysis_second':self.intercept,
                'standard_error_slope':self.slope_error,'sample_dof':self.degrees_of_freedom,
                'chi_square':self.chi_square,'two_tailed_probability':float(likelihood),
                'leave_one_repeat_out_RMS':self.leave_out_rms}


def _row_trend(transfer,noise,minimum):
    times=transfer.observed_clock_s[:,1]
    if len(times)<minimum:
        return None
    elapsed=times-times[0]
    quadrature=transfer.voltage_waves
    amplitude=np.abs(quadrature)
    floor=max(noise,1e-12)
    ref=quadrature.mean()
    relative=quadrature*np.exp(-1j*np.angle(ref))
    real_gain=Ramp.fit(elapsed,relative.real,np.full(len(times),floor))
    imag_gain=Ramp.fit(elapsed,relative.imag,np.full(len(times),floor))
    if real_gain is None or imag_gain is None:
        return None
    independent_current=np.abs(transfer.measured_currents)
    raw_gain=Ramp.fit(elapsed,independent_current,np.full(len(times),max(independent_current.mean()*1e-4,1e-8)))
    drift_real=real_gain.public()
    drift_imag=imag_gain.public()
    combined=min(drift_real['two_tailed_probability'],drift_imag['two_tailed_probability'])*2
    return {'source':transfer.source,'pickup_index':list(transfer.pickup),
            'first_current_clock_s':float(times[0]),'time_window_s':float(np.ptp(times)),
            'actual_support_repetitions':list(transfer.repeats),'phasor_I_along_average':drift_real,'phasor_Q_orthogonal_to_average':drift_imag,
            'amplitude_range_ohms':[float(amplitude.min()),float(amplitude.max())],
            'source_amplitude_ma':raw_gain.public() if raw_gain else None,
            'unadjusted_two_component_probability':combined if combined<=1. else 1.,
            'independent_repeat_rms_ohms':float(np.sqrt(np.mean(abs(quadrature-ref)**2)))}


def _false_discovery(probabilities,threshold):
    count=len(probabilities)
    if not count:
        return []
    sequence=np.argsort(probabilities)
    ranks=np.arange(1,count+1)
    compared=np.asarray(probabilities)[sequence]
    accepted=np.flatnonzero(compared<=threshold*ranks/count)
    groups=np.zeros(count,bool)
    if len(accepted):
        groups[sequence[:accepted.max()+1]]=True
    return groups.tolist()


def repeat_audit(archive,band,minimum=5,false_discovery=.05):
    min_blocks=integral(minimum,'Independent repeated samples for drift',4,40)
    tolerance=real(false_discovery,'Repeat-set false discovery rate',.001,.25)
    electrical=Acquisition(archive)
    raw=electrical.group(band,minimum=min_blocks)
    trends=[]
    for transfer in raw:
        fluctuation=archive.recorder.voltage_noise_mv*np.sqrt(2)/max(np.mean(abs(transfer.measured_currents)),1e-6)
        trace=_row_trend(transfer,fluctuation,min_blocks)
        if trace is not None:
            trends.append(trace)
    values=[item['unadjusted_two_component_probability'] for item in trends]
    keeps=_false_discovery(values,tolerance)
    by_source=defaultdict(list)
    for item,qualify in zip(trends,keeps):
        item['drift_observed']=qualify
        by_source[item['source']].append(item['independent_repeat_rms_ohms'])
    trace=[{'source':source,'supported_pairs':len(noise),'median_repeat_RMS_ohms':float(np.median(noise))}
           for source,noise in sorted(by_source.items())]
    return {'frequency':archive.bands[band].public(),'FDR_limit':tolerance,'minimum_required_repeats':min_blocks,
            'actually_analyzed_pickup_pairs':len(trends),'picked_up_drift_count':sum(keeps),'repeats_by_source':trace,
            'coverage':electrical.coverage(band),'drift_curves':trends,
            'basis':'Trends use original current-clock arrival times and measured transfer from paired voltage and current phasors.'}


def _power_current_matrix(archive,band,acq,role):
    used=[]
    stamps=[]
    vectors=[]
    powers=[]
    for i,source in enumerate(archive.drives):
        if source.use not in role:
            continue
        read=acq.repetitions(band,i)
        if read.accepted.sum()<2:
            continue
        stamps.append([float(read.clock[read.accepted,0].min()), float(read.clock[read.accepted,1].max())])
        vector=read.unit_current[read.accepted].mean(axis=0)
        used.append(source)
        vectors.append(vector)
        powers.append(float(np.linalg.norm(read.current_zero_sum[read.accepted].mean(axis=0))))
    if len(vectors)<2:
        raise InputError('At least two distinct supported physical sources are needed to evaluate electrical coverage.')
    return used,np.asarray(vectors),stamps,powers


def wiring_rank(archive,band,role=None,floor=1e-4):
    floor=real(floor,'Relative effective current singular value',1e-8,.5)
    mode={'training'} if role is None else {role}
    if not mode<={'training','held','audit'}:
        raise InputError('Select actual training, held or audit sources for the current space.')
    acquisition=Acquisition(archive)
    ready,signals,clocks,amp=_power_current_matrix(archive,band,acquisition,mode)
    space=null_space(np.ones((1,len(archive.electrodes))))
    matrix=signals@space
    stacked=np.r_[matrix.real,matrix.imag]
    _,scale,basis=np.linalg.svd(stacked,full_matrices=True)
    rank=int((scale>scale[0]*floor).sum())
    unknown=(space@basis[rank:].T)
    known=(space@basis[:rank].T)
    actual_pattern_distance=np.sqrt(np.sum(abs(signals[:,None,:]-signals[None,:,:])**2,axis=-1))
    repeatable_source={'known':[float(x) for x in np.linalg.norm(known,axis=1)],
                       'unknown':[float(x) for x in np.linalg.norm(unknown,axis=1)]}
    gram=matrix@matrix.conj().T
    norms=np.maximum(np.sqrt(np.real(np.diag(gram))),1e-20)
    coherence=np.abs(gram)/np.outer(norms,norms)
    heat=np.clip(coherence,0.,1.)
    used_count=len(ready)
    return {
        'physical_frequency':archive.bands[band].public(),'role':next(iter(mode)),
        'active_source_count':used_count,'terminal_names':list(archive.electrodes),
        'actual_current_source_ids':[source.id for source in ready],'source_native_clock_ranges_s':clocks,'independent_wired_current_norms_ma':amp,
        'admissible_zero_sum_terminal_rank':len(archive.electrodes)-1,'actual_supported_rank':rank,
        'relative_singular_cutoff':floor,'absolute_singular_values':scale.tolist(),
        'terminal_known_unknown_euclidean_projections':repeatable_source,
        'source_pair_distances':actual_pattern_distance.tolist(),'normalized_source_overlap':heat.tolist(),
        'effective_excitations_by_terminal':np.sum(abs(signals)>.12,axis=0).tolist(),
        'supported_source_reconstruction_basis':known.T.tolist(),
    }


def _danger_terminals(record,source_rows):
    aggregated=defaultdict(list)
    for row in record['rows']:
        indexes=set(row['from_pickup_index'])|set(row['reverse_pickup_index'])
        for name in (row['from_source'],row['reverse_source']):
            indexes.update(source_rows[name].drive_contacts)
        for terminal in indexes:
            aggregated[terminal].append(row['joint_standardized_difference'])
    return aggregated


def reciprocal_audit(archive,band):
    acq=Acquisition(archive)
    data=reciprocal_groups(acq,band)
    labels={row.id:row for row in archive.drives}
    by_terminal=_danger_terminals(data,labels)
    annotations=[]
    for index,terminal in enumerate(archive.electrodes):
        samples=by_terminal.get(index,[])
        flags=sum(x>3.5 for x in samples)
        annotations.append({'terminal':terminal,'matched_physical_pairs':len(samples),
                            'per_terminal_residual_median':float(np.median(samples)) if samples else None,
                            'disagreement_count':flags,
                            'possible_pickup_quality_issue':flags>max(2,len(samples)*.22)})
    allwired=defaultdict(set)
    grouped=acq.group(band)
    for item in grouped:
        if len(item.wired)==2:
            drive,_=canonical(item.wired)
            sense,_=canonical(item.pickup)
            allwired[drive].add(sense)
    missing=sorted((a,b) for a,senses in allwired.items() for b in senses if a not in allwired.get(b,set()))
    return data|{'physical_band':archive.bands[band].public(),'terminal_summary':annotations,
                 'scheduled_without_independent_reverse':[{'drive_index':list(a),'sense_index':list(b)} for a,b in missing],
                 'valid_pair_basis':'Opposite wired current and pickup were independently observed on disjoint terminal pairs with exact sign handling.',
                 'training_roles_withdrawn':sorted({line.use for line in archive.drives if not any(row.source==line.id for row in grouped)})}


def repeat_spatial_weights(archive,band,one):
    acq=Acquisition(archive)
    reads=acq.repetitions(band,one)
    current=reads.unit_current
    known=reads.accepted
    if known.sum()<2:
        raise InputError('Two held repeats are required for a current consistency plot.')
    proposed=current[known]
    ideal=proposed.mean(axis=0)
    data=[]
    for i,row in enumerate(current):
        witness=float(np.linalg.norm(row-ideal)) if known[i] else None
        data.append({'repeat':i,'source_clock_s':float(reads.clock[i,1]),
                     'measurement_clock_s':float(reads.clock[i,0]),'allowed':bool(known[i]),
                     'deviation_from_mean_current_phasor':witness,'current_phasors':complex_parts(row).tolist(),
                     'reason':reads.reason[i]})
    draws=archive.arrays['current_iq'][band,one][known]
    native=from_parts(draws)*archive.recorder.current_ma_per_adu
    return {'source':archive.drives[one].id,'frequency':archive.bands[band].id,'repeats':data,
            'means_current_normalized':complex_parts(ideal).tolist(),
            'original_terminal_average_ma':complex_parts(native.mean(axis=0)).tolist()}
