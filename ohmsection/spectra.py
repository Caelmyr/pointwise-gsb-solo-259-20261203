"""Reconstruct separated dissipative and dispersive images across true measured frequencies."""

from dataclasses import dataclass

import numpy as np

from .contact import read_source
from .electrical import Acquisition
from .fem import ElectrodeModel, complex_parts
from .inverse import SolveOptions, huber_weights, linear_step, spatial_penalty
from .topology import Chamber
from .units import InputError


@dataclass(frozen=True)
class SpectralRecord:
    archive: object
    index: int
    contact: object
    observed: object
    held_drives: object

    @property
    def frequency(self):
        return self.archive.bands[self.index]

    @property
    def scale(self):
        return self.frequency.physical_hz/1000.

    def evaluate(self,model,bulk,reactive):
        return model.create(bulk+1j*self.scale*reactive,self.contact.checked())

    def forecast(self,model,bulk,reactive):
        state=self.evaluate(model,bulk,reactive)
        target=self.observed
        expected=state.observations(target.currents,target.pairs)
        return state,expected


def _spectral_rows(archive,acquisition,minimum,selected,side,correlated=False):
    if len(archive.bands)<3 or not any(item.held for item in archive.bands):
        raise InputError('Spectral separation requires two observed fitting frequencies and at least one distinct held frequency.')
    records=[]
    omissions=[]
    for index,band in enumerate(archive.bands):
        if band.held!=side:
            continue
        rows=acquisition.group(index,role={'training','held','audit'} if side else {'training'},
                               minimum=minimum,sources=None if side else selected)
        measured=read_source(archive,index)
        if len(rows)<12 or len({row.source for row in rows})<3 or not measured.support.all():
            omissions.append({'actual_hz':band.physical_hz,'band_id':band.id,
                              'reason':'Insufficient independent sources, pickups or contact support.'})
            continue
        from .electrical import TransferBatch
        paired=TransferBatch.create(rows,correlated)
        held=acquisition.group(index,role={'held'},minimum=minimum)
        records.append(SpectralRecord(archive,index,measured,paired,None if not held else TransferBatch.create(held,correlated)))
    limit=4400
    if sum(len(item.observed.rows) for item in records)>limit:
        raise InputError(f'Limit the spectral fit to a supported set of {limit} physical transfer rows.')
    return records,omissions


@dataclass(frozen=True)
class SpectralState:
    model: ElectrodeModel
    mask: np.ndarray
    baseline_real: np.ndarray
    baseline_beta: np.ndarray
    training: tuple
    penalty: object
    prior: np.ndarray
    policy: SolveOptions

    @property
    def count(self):
        return int(self.mask.sum())

    def _maps(self,vector):
        bulk=self.baseline_real.copy()
        beta=self.baseline_beta.copy()
        bulk[self.mask],beta[self.mask]=vector[:self.count],vector[self.count:]
        return bulk,beta

    def trim(self,guess):
        change=guess.copy()
        change[:self.count]=np.clip(change[:self.count],self.policy.real_low,self.policy.real_high)
        change[self.count:]=np.clip(change[self.count:],0,self.policy.imaginary_high)
        return change

    def current(self,vector):
        bulk,beta=self._maps(vector)
        states=[]
        residuals=[]
        for band in self.training:
            state,predicted=band.forecast(self.model,bulk,beta)
            states.append(state)
            residuals.append(band.observed.real_whiten(band.observed.values-predicted))
        return bulk,beta,states,np.concatenate(residuals)

    def matrix(self,states):
        matrices=[]
        for band,factor in zip(self.training,states):
            transfer=band.observed
            jac=factor.sensitivity(transfer.currents,transfer.pairs)[:,self.mask]
            complete=np.hstack((jac,1j*band.scale*jac))
            matrices.append(transfer.real_whiten_jacobian(complete))
        return np.vstack(matrices)


def _condition_scales(evidence):
    log=np.log([one.frequency.physical_hz for one in evidence])
    if len(log)<2 or np.ptp(log)<np.log(1.45):
        raise InputError('Captured fitting frequencies must overlap their physical support and span a frequency ratio of 1.45 or more.')
    return {'frequency_ratio':float(np.exp(np.ptp(log))),'smallest_spacing_ratio':float(np.exp(np.min(np.diff(log))))}


def _evaluate_report(record,model,sigma,beta,from_scope):
    state,predicted=record.forecast(model,sigma,beta)
    log=record.observed.diagnostics(predicted)
    result={'frequency':record.frequency.public(),'actually_used_source_count':len({row.source for row in record.observed.rows}),
            'measured_contact_basis':record.contact.archive,'residuals':log,
            'role':from_scope,'qualification':'consistent' if log['whitened_RMS_per_component']<=3.5 else 'resolved disagreement'}
    if record.held_drives is not None and from_scope=='fit frequency':
        actual=record.held_drives
        prediction=state.observations(actual.currents,actual.pairs)
        result['unused_drive_report']=actual.diagnostics(prediction)
    return result


def solve_spectrum(archive,raw=None):
    options=SolveOptions.read(raw)
    if options.component!='complex':
        raise InputError('Electrical spectral separation requires the complex sheet model.')
    acq=Acquisition(archive)
    allowed={item.id for item in archive.drives if item.use=='training'}
    if options.only_sources is not None and not set(options.only_sources)<=allowed:
        raise InputError('The selected set contains a source physically held out from spectral estimation.')
    ready,missed_fit=_spectral_rows(archive,acq,options.minimum_repeats,options.only_sources,False,options.correlated)
    check,missed_check=_spectral_rows(archive,acq,options.minimum_repeats,None,True,options.correlated)
    spacing=_condition_scales(ready)
    if not check:
        raise InputError('No separate physical held frequency has enough valid electrical data.')
    chamber=Chamber.from_archive(archive)
    mask=options.cells(chamber)
    start_real=np.full(chamber.size,np.clip(archive.reference.sigma_s,options.real_low,options.real_high))
    start_beta=np.full(chamber.size,min(archive.reference.reactive_s_at_1khz,options.imaginary_high))
    initial=np.r_[start_real[mask],start_beta[mask]]
    state=SpectralState(ElectrodeModel(chamber),mask,start_real,start_beta,tuple(ready),
                        spatial_penalty(chamber,mask,2),initial,options)
    vector=initial.copy()
    sigma,beta,models,residual=state.current(vector)
    matrix=state.matrix(models)
    norm=np.linalg.norm(matrix,axis=0)
    n=state.count
    rscale=max(float(np.median(norm[:n])),1e-8)
    bscale=max(float(np.median(norm[n:])),1e-8)
    weights=np.r_[np.full(state.penalty.shape[0]//2,rscale),np.full(state.penalty.shape[0]//2,bscale)]
    penalty=state.penalty.multiply(weights[:,None]).tocsr()
    weight=options.prior_strength
    def risk(err,change):
        ridge=weight*(penalty@(change-initial))
        return float(np.sum(32*(np.sqrt(1+(err/4)**2)-1))+ridge@ridge)
    objective=risk(residual,vector)
    book=[]
    for turn in range(options.iterations):
        if turn:
            matrix=state.matrix(models)
        robust=huber_weights(residual,4.)
        dx=linear_step(matrix*robust[:,None],penalty,weight,np.r_[residual*robust,-weight*(penalty@(vector-initial))])
        after=None
        for fraction in (1.,.5,.25,.125,.0625):
            trial=state.trim(vector+dx*fraction)
            new_sigma,new_beta,mats,error=state.current(trial)
            new_objective=risk(error,trial)
            if new_objective<objective:
                after=[fraction,trial,new_sigma,new_beta,mats,error,new_objective]
                break
        accepted=after is not None
        book.append({'update':turn+1,'objective_before':objective,'objective_after':after[-1] if accepted else None,
                     'step_coefficient':after[0] if accepted else None,
                     'normalized_training_RMS_before':float(np.sqrt(np.mean(residual**2))),
                     'combined_correction_norm_s':float(np.linalg.norm(dx))})
        if not accepted:
            break
        _,vector,sigma,beta,models,residual,objective=after
        if np.linalg.norm(dx)<3e-5:
            break
    raster=chamber.raster(options.raster_width)
    image_sigma,ok=raster.from_cells(sigma,mask)
    image_beta,_=raster.from_cells(beta,mask)
    fit=[_evaluate_report(item,state.model,sigma,beta,'fit frequency') for item in ready]
    checks=[_evaluate_report(item,state.model,sigma,beta,'independent held frequency') for item in check]
    return {
        'model':'sheet admittance sigma + j × beta_1kHz × f / 1000 Hz',
        'qualification':'consistent with available held frequencies' if all(row['qualification']=='consistent' for row in checks)
                        else 'held frequencies disagree with the adopted material law',
        'actual_frequency_spacing':spacing,'analysis_bounds':options.public(),
        'frequencies_used':fit,'independent_frequencies':checks,'insufficient_frequency_records':missed_fit+missed_check,
        'spectral_fit_steps':book,'sigma_triangle_s':sigma.tolist(),'beta_1khz_triangle_s':beta.tolist(),'active':mask.tolist(),
        'raster':raster.public()|{'conductance_s':image_sigma.tolist(),'susceptance_at_1khz_s':image_beta.tolist(),'support':ok.tolist()},
        'scope':'This reports a two-term material law over observed frequencies. A held fit does not prove an unmeasured resonance is absent.',
        'ranges':{'sigma_s':[float(sigma[mask].min()),float(sigma[mask].max())],
                  'beta_1khz_s':[float(beta[mask].min()),float(beta[mask].max())]},
    }


def trace_frequency(archive,shot,pickup,minimum=2):
    a,b=pickup
    trace=[]
    acq=Acquisition(archive)
    for index,frequency in enumerate(archive.bands):
        rows=acq.rows(index,shot,minimum=minimum)
        found=[row for row in rows if row.pickup in ((a,b),(b,a))]
        if not found:
            trace.append({'band':frequency.public(),'measured_ohms':None,'usable':False})
            continue
        pair=found[0]
        directed=pair.estimate if pair.pickup==(a,b) else -pair.estimate
        trace.append({'band':frequency.public(),'measured_ohms':complex_parts(directed).tolist(),
                      'amplitude_ohms':float(abs(directed)),'phase_deg':float(np.degrees(np.angle(directed))),
                      'observation_std_ohms':pair.standard,'usable':True,'repetitions':list(pair.repeats)})
    return {'source':archive.drives[shot].id,'pickup':[archive.electrodes[i] for i in pickup],'frequency_samples':trace}
