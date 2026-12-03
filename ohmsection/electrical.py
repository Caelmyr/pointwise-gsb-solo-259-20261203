"""Follow the electrical recorder from native ADC words to complex transfer rows."""

from collections import defaultdict
from dataclasses import dataclass
from functools import cached_property

import numpy as np

from .fem import channels, complex_parts, from_parts
from .joint_noise import NoiseModel
from .units import InputError, integral


GAIN_GUARD=0.12
SUM_GUARD=0.04
PHASE_GUARD=0.42
REPEAT_MIN=2


def _decodable(raw,recorded,limit):
    return np.asarray(recorded,bool)&(np.max(np.abs(raw.astype(np.int32)),axis=-1)<limit)


def _variance(values,floor):
    points=complex_parts(values)
    if len(points)<2:
        return np.eye(2)*floor**2
    variance=np.cov(points.T,ddof=1)/len(points)
    return variance+np.eye(2)*floor**2


def _opt_number(value):
    return float(value) if np.isfinite(value) else None


def pair_display(values,keep=None):
    value=complex_parts(values).tolist()
    if keep is None:
        return value
    return [one if follows else None for one,follows in zip(value,keep)]


@dataclass(frozen=True)
class RecorderRead:
    voltage: np.ndarray
    current: np.ndarray
    voltage_mask: np.ndarray
    current_mask: np.ndarray
    current_zero_sum: np.ndarray
    phase_reference: np.ndarray
    accepted: np.ndarray
    reason: tuple
    clock: np.ndarray

    @property
    def unit_current(self):
        corrected=np.zeros_like(self.current_zero_sum)
        np.divide(self.current_zero_sum,self.phase_reference[:,None],where=self.accepted[:,None],out=corrected)
        return corrected


@dataclass(frozen=True)
class Transfer:
    source: str
    role: str
    wired: tuple
    pickup: tuple
    estimate: complex
    covariance: np.ndarray
    drive: np.ndarray
    repeats: tuple
    voltage_waves: np.ndarray
    measured_currents: np.ndarray
    observed_clock_s: np.ndarray

    @property
    def standard(self):
        return float(np.sqrt(np.trace(self.covariance)))

    @property
    def coordinate(self):
        return self.source,self.pickup

    def public(self,electrodes):
        return {
            'source':self.source,'role':self.role,'drive':[electrodes[i] for i in self.wired],
            'pickup':[electrodes[i] for i in self.pickup],'pickup_index':list(self.pickup),
            'transfer_ohms':complex_parts(self.estimate).tolist(),
            'amplitude_ohms':float(abs(self.estimate)),'phase_degrees':float(np.degrees(np.angle(self.estimate))),
            'mean_covariance_ohms2':self.covariance.tolist(),'standard_error_ohms':self.standard,
            'actual_normalized_currents':complex_parts(self.drive).tolist(),'supported_repetition_indices':list(self.repeats),
            'support_repeats':len(self.repeats),'pickup_repeats_ohms':complex_parts(self.voltage_waves).tolist(),
            'drive_repeats_ma':complex_parts(self.measured_currents).tolist(),
            'voltage_current_clock_s':self.observed_clock_s.tolist(),
        }


@dataclass(frozen=True)
class TransferBatch:
    rows: tuple
    values: np.ndarray
    currents: np.ndarray
    pairs: np.ndarray
    covariance: np.ndarray
    correlated: bool=False

    @classmethod
    def create(cls,rows,correlated=False):
        selected=tuple(rows)
        if not selected:
            raise InputError('This observable has no supported native pickup differences.')
        return cls(selected,np.asarray([one.estimate for one in selected]),
                   np.stack([one.drive for one in selected]),np.stack([one.pickup for one in selected]),
                   np.stack([one.covariance for one in selected]),correlated)

    def select(self,repetitions):
        return type(self).create((row for row,keep in zip(self.rows,repetitions) if keep),self.correlated)

    @cached_property
    def whiteners(self):
        return np.linalg.inv(np.linalg.cholesky(self.covariance))

    @cached_property
    def noise_model(self):
        return NoiseModel.build(self.rows,self.whiteners)

    def real_whiten(self,delta):
        if self.correlated:
            return self.noise_model.apply(delta)
        return np.einsum('rij,rj->ri',self.whiteners,complex_parts(delta)).reshape(-1)

    def real_whiten_jacobian(self,delta):
        if self.correlated:
            return self.noise_model.apply_jacobian(delta)
        real=np.moveaxis(complex_parts(delta),-1,1)
        return np.einsum('rij,rjc->ric',self.whiteners,real).reshape(2*len(self.rows),-1)

    def diagnostics(self,estimate):
        diff=self.values-estimate
        whitened=self.real_whiten(diff).reshape(-1,2)
        norms=np.linalg.norm(whitened,axis=1)
        per_source=defaultdict(list)
        for row,trial,error,normal in zip(self.rows,estimate,diff,norms):
            per_source[row.source].append((row,trial,error,normal))
        return {
            'supported_transfer_count':len(self.rows),
            'uncertainty_basis':'recorded-correlated' if self.correlated else 'independent-pair covariance',
            'complex_RMS_ohms':float(np.sqrt(np.mean(abs(diff)**2))),
            'whitened_RMS_per_component':float(np.sqrt(np.mean(whitened**2))),
            'largest_standardized_row':float(norms.max()),
            'per_source':[{'source':source,'count':len(group),'RMS_ohms':float(np.sqrt(np.mean([abs(x[2])**2 for x in group])))}
                          for source,group in per_source.items()],
            'rows':[{'source':row.source,'pickup_index':list(row.pickup),'measured_ohms':complex_parts(row.estimate).tolist(),
                     'predicted_ohms':complex_parts(trial).tolist(),'residual_ohms':complex_parts(error).tolist(),
                     'normalized_residual':float(normal)} for row,trial,error,normal in zip(self.rows,estimate,diff,norms)]
        }


def _read_repetitions(archive,band,shot):
    native=archive.arrays
    source=archive.drives[shot]
    recorder=archive.recorder
    raw_v=native['voltage_iq'][band,shot]
    raw_i=native['current_iq'][band,shot]
    voltage=from_parts(raw_v)*recorder.voltage_mv_per_adu
    current=from_parts(raw_i)*recorder.current_ma_per_adu
    vm=_decodable(raw_v,native['voltage_support'][band,shot],recorder.max_code)
    im=_decodable(raw_i,native['current_support'][band,shot],recorder.max_code)
    clock=native['clocks_s'][band,shot]
    rotated=voltage*np.exp(-2j*np.pi*archive.bands[band].physical_hz*(clock[:,0]-clock[:,1]))[:,None]
    wired=np.asarray(source.drive_contacts)
    unwired=np.ones(len(archive.electrodes),bool)
    unwired[wired]=False
    born=current[:,wired]
    compensated=np.zeros_like(current)
    drive_error=born.sum(axis=1)/len(wired)
    compensated[:,wired]=born-drive_error[:,None]
    injected=compensated[:,wired[0]]
    if source.kind=='distributed':
        supplied=np.asarray(wired)[np.argmax(np.median(np.abs(born),axis=0))]
        injected=compensated[:,supplied]
    present=im[:,wired].all(axis=1)
    closure=np.abs(born.sum(axis=1))
    leakage=np.max(np.abs(np.where(im[:,unwired],current[:,unwired],0.)),axis=-1) if unwired.any() else np.zeros(len(clock))
    noise=recorder.current_noise_ma
    uncertain_phase=2*np.pi*archive.bands[band].physical_hz*recorder.reference_sigma_s
    accepted=[]
    reason=[]
    for i,known in enumerate(present):
        label=None
        if not known:
            label='missing or capped source terminal current'
        elif np.abs(injected[i])<max(8*noise,GAIN_GUARD*source.nominal_ma):
            label='measured source phasor below physical normalization floor'
        elif closure[i]>max(9*noise,SUM_GUARD*source.nominal_ma):
            label='independent source currents do not close'
        elif leakage[i]>max(6*noise,0.025*source.nominal_ma):
            label='driving current detected on an unconnected pickup terminal'
        elif uncertain_phase>PHASE_GUARD:
            label='source clock uncertainty exceeds available phase support'
        accepted.append(label is None)
        reason.append(label)
    return RecorderRead(rotated,current,vm,im,compensated,injected,np.asarray(accepted),tuple(reason),clock)


class Acquisition:
    def __init__(self,archive):
        self.archive=archive
        self._cache={}

    def repetitions(self,band,shot):
        token=band,shot
        if token not in self._cache:
            self._cache[token]=_read_repetitions(self.archive,band,shot)
        return self._cache[token]

    def rows(self,band,shot,minimum=REPEAT_MIN,drive_pickup=False):
        source=self.archive.drives[shot]
        read=self.repetitions(band,shot)
        variance=self.archive.recorder.voltage_noise_mv
        current_noise=self.archive.recorder.current_noise_ma
        timing=self.archive.recorder.reference_sigma_s*2*np.pi*self.archive.bands[band].physical_hz
        estimates=[]
        for pickup in source.receive:
            if not drive_pickup and any(terminal in source.drive_contacts for terminal in pickup):
                continue
            a,b=pickup
            take=read.accepted&read.voltage_mask[:,a]&read.voltage_mask[:,b]
            if take.sum()<minimum:
                continue
            voltage=read.voltage[take,a]-read.voltage[take,b]
            currents=read.phase_reference[take]
            data=voltage/currents
            reference=np.median(abs(currents))
            nonrepeat=np.hypot(variance*np.sqrt(2)/reference, current_noise*np.median(abs(data))/reference)
            fixed_phase=max(1e-10,timing*np.median(abs(data)))
            delta=data.mean()
            covariance=_variance(data,nonrepeat/np.sqrt(len(data)))+np.eye(2)*fixed_phase**2
            estimates.append(Transfer(source.id,source.use,source.drive_contacts,pickup,delta,covariance,
                                      read.unit_current[take].mean(axis=0),tuple(np.flatnonzero(take).tolist()),
                                      data,currents,read.clock[take]))
        return tuple(estimates)

    def group(self,band,role=None,minimum=REPEAT_MIN,drive_pickup=False,sources=None):
        return tuple(row for index,shot in enumerate(self.archive.drives)
                     if (role is None or shot.use in role) and (sources is None or shot.id in sources)
                     for row in self.rows(band,index,minimum,drive_pickup))

    def batch(self,band,role=None,minimum=REPEAT_MIN,drive_pickup=False,sources=None,correlated=False):
        return TransferBatch.create(self.group(band,role,minimum,drive_pickup,sources),correlated)

    def view(self,band,shot,repetition):
        archive=self.archive
        data=self.repetitions(band,shot)
        i=integral(repetition,'Native repetition index',0,archive.repetitions-1)
        supplied=archive.drives[shot]
        native=archive.arrays
        limit=archive.recorder.max_code
        result={
            'voltage_clock_s':float(data.clock[i,0]),'current_clock_s':float(data.clock[i,1]),
            'clock_delta_s':float(data.clock[i,0]-data.clock[i,1]),'accepted':bool(data.accepted[i]),'withheld_reason':data.reason[i],
            'voltage_mv_source_clock':pair_display(data.voltage[i],data.voltage_mask[i]),
            'current_ma':pair_display(data.current[i],data.current_mask[i]),
            'voltages_adc':native['voltage_iq'][band,shot,i].tolist(),'currents_adc':native['current_iq'][band,shot,i].tolist(),
            'voltage_support':data.voltage_mask[i].tolist(),'current_support':data.current_mask[i].tolist(),
            'voltage_capped':(abs(native['voltage_iq'][band,shot,i].astype(int))>=limit).any(axis=1).tolist(),
            'current_capped':(abs(native['current_iq'][band,shot,i].astype(int))>=limit).any(axis=1).tolist(),
            'electrodes':list(archive.electrodes),'frequency':archive.bands[band].public(),
            'source':supplied.public(),'repetition':i,'repetitions':archive.repetitions,
            'reason_by_repetition':list(data.reason),'normalized_source_currents':complex_parts(data.unit_current[i]).tolist()
        }
        if 'branch_shunt_iq' in native:
            codes=native['branch_shunt_iq'][band,shot,i]
            valid=bool(native['branch_support'][band,shot,i] and np.max(abs(codes.astype(int)))<limit)
            result['separate_shunt_capture']={'unfiltered_adc_iq':codes.tolist(),'support':valid,
                                              'calibrated_voltage_mv':complex_parts(from_parts(codes)*archive.recorder.voltage_mv_per_adu).tolist() if valid else None,
                                              'shunt_ohms':archive.recorder.shunt_ohms}
        return result

    def native_raster(self,band,repetition,name,quadrature):
        if name not in ('voltage','current') or quadrature not in ('I','Q'):
            raise InputError('Choose a physical current or voltage raster and its actual I or Q values.')
        field=self.archive.arrays
        i=integral(repetition,'Physical repetition index',0,self.archive.repetitions-1)
        word=field[name+'_iq'][band,:,i]
        actual=field[name+'_support'][band,:,i]
        support=_decodable(word,actual,self.archive.recorder.max_code)
        frame=word[...,int(quadrature=='Q')]
        return {'image':frame.tolist(),'support':support.tolist(),'source_labels':[v.id for v in self.archive.drives],
                'terminal_labels':list(self.archive.electrodes),'unit':'native ADC code','component':quadrature,'kind':name}

    def coverage(self,band):
        archive=self.archive
        results=[]
        terminal_voltage=np.zeros(len(archive.electrodes),int)
        terminal_current=np.zeros(len(archive.electrodes),int)
        for index,shot in enumerate(archive.drives):
            read=self.repetitions(band,index)
            valid=read.accepted
            terminal_voltage+=read.voltage_mask[valid].sum(axis=0)
            terminal_current+=read.current_mask[valid].sum(axis=0)
            supported=self.rows(band,index)
            measured_roles={key:read.reason.count(key) for key in sorted({item for item in read.reason if item is not None})}
            if not supported:
                minimum=float('nan')
                median=float('nan')
            else:
                errors=[row.standard for row in supported]
                minimum=min(errors)
                median=float(np.median(errors))
            from_min=float(np.min(read.clock[valid])) if valid.any() else None
            through=float(np.max(read.clock[valid])) if valid.any() else None
            results.append({'source':shot.id,'role':shot.use,'voltage_pairs_offered':len(shot.receive),
                            'voltage_pairs_supported':len(supported),'accepted_repetitions':int(valid.sum()),
                            'native_clock_range_s':[from_min,through],'reasons':measured_roles,
                            'best_noise_ohms':_opt_number(minimum),'median_noise_ohms':_opt_number(median)})
        return {'rows':results,'terminal_voltage_observation_count':terminal_voltage.tolist(),
                'terminal_current_observation_count':terminal_current.tolist()}


def pickup_repeatability(acquisition,band,shot):
    """Show the real quadrature covariance and supported phasor angles of one pickup."""
    archive=acquisition.archive
    declared=archive.drives[shot]
    rows=acquisition.rows(band,shot)
    evidence=[]
    for measured in rows:
        ray=measured.estimate
        covariance=measured.covariance
        power=abs(ray)**2
        if power<=1e-18:
            polar_uncertainty={'phase_standard_error_deg':None,'relative_amplitude_standard_error':None,
                               'status':'phase unresolved at zero observed amplitude'}
        else:
            normal=np.asarray([ray.real,ray.imag])/power
            rotation=np.asarray([-ray.imag,ray.real])/power
            magnitude=float(np.sqrt(normal@covariance@normal))
            phase=float(np.degrees(np.sqrt(rotation@covariance@rotation)))
            polar_uncertainty={'phase_standard_error_deg':phase,'relative_amplitude_standard_error':magnitude,
                               'status':'available' if magnitude<=.5 else 'low amplitude for phase authority'}
        spec=np.linalg.eigvalsh(covariance)
        evidence.append({'four_terminal_pickup':list(measured.pickup),
                         'support_in_accepted_current_blocks':len(measured.repeats),
                         'support_fraction_of_original_repeats':len(measured.repeats)/archive.repetitions,
                         'complex_mean_ohm':complex_parts(ray).tolist(),
                         'principal_noise_std_ohms':np.sqrt(spec).tolist(),
                         'native_time_span_s':float(np.ptp(measured.observed_clock_s[:,1]))}|polar_uncertainty)
    return {'actual_source_id':declared.id,'physical_frequency':archive.bands[band].public(),
            'absolute_repeat_count':archive.repetitions,'pickup_confidence_profiles':evidence}


def canonical(pair):
    a,b=pair
    return ((a,b),1) if a<b else ((b,a),-1)


def reciprocal_groups(acquisition,band):
    """Only fwd/rev originals with distinct source IDs and actual bipolar wiring."""
    reverse=defaultdict(list)
    electrodes=acquisition.archive.electrodes
    for row in acquisition.group(band):
        if len(row.wired)!=2:
            continue
        source,sp=canonical(row.wired)
        measure,mp=canonical(row.pickup)
        if set(source)&set(measure):
            continue
        ideal=channels(len(electrodes),[row.wired])[0]
        disagreement=float(np.max(abs(row.drive-ideal)))
        if disagreement>0.018:
            continue
        reverse[(source,measure)].append((row,sp*mp))
    pairs=[]
    for (left,right),measurements in sorted(reverse.items()):
        if left>=right:
            continue
        for forward,pf in measurements:
            for backward,pb in reverse.get((right,left),()):
                if forward.source==backward.source:
                    continue
                a,b=pf*forward.estimate,pb*backward.estimate
                delta=a-b
                covariance=forward.covariance+backward.covariance
                metric=float(np.linalg.norm(np.linalg.solve(np.linalg.cholesky(covariance),complex_parts(delta))))
                pairs.append({'from_source':forward.source,'from_pickup_index':list(forward.pickup),
                              'reverse_source':backward.source,'reverse_pickup_index':list(backward.pickup),
                              'forward_independent_ohms':complex_parts(a).tolist(),'reverse_independent_ohms':complex_parts(b).tolist(),
                              'signed_difference_ohms':complex_parts(delta).tolist(),'joint_standardized_difference':metric,
                              'status':'consistent' if metric<=3.5 else 'disagrees',
                              'independent_repetitions':[list(forward.repeats),list(backward.repeats)],
                              'joint_covariance_ohms2':covariance.tolist()})
    return {'rows':pairs,'jointly_supported_count':len(pairs),'consistent_count':sum(p['status']=='consistent' for p in pairs)}
