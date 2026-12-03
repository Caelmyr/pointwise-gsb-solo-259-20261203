"""Matched change imaging backed by two independent electrical acquisitions."""

from collections import defaultdict
from dataclasses import dataclass

import numpy as np

from .contact import independent_visits, matching_band, read_source, shared_geometry
from .electrical import Acquisition, canonical
from .fem import ElectrodeModel, complex_parts
from .inverse import SolveOptions, huber_weights, linear_step, nonlinear, spatial_penalty
from .topology import Chamber
from .units import InputError


@dataclass(frozen=True)
class MatchedTransfer:
    target: tuple
    reference: tuple
    values: np.ndarray
    covariance: np.ndarray
    currents_target: np.ndarray
    currents_ref: np.ndarray
    pickups: np.ndarray
    whiteners: np.ndarray

    def whiten(self,values):
        return np.einsum('rij,rj->ri',self.whiteners,complex_parts(values)).ravel()

    def design(self,matrix):
        real=np.moveaxis(complex_parts(matrix),-1,1)
        return np.einsum('rij,rjk->rik',self.whiteners,real).reshape(2*len(matrix),-1)

    def results(self,estimate):
        actual=self.values-estimate
        return {'complex_residual_RMS_ohms':float(np.sqrt(np.mean(abs(actual)**2))),
                'normalized_residual_RMS':float(np.sqrt(np.mean(self.whiten(actual)**2))),
                'matched_pairs':len(self.target),'rows':[{
                    'target_source':a.source,'reference_source':b.source,'pickup_index':pair.tolist(),
                    'target_repeat_count':len(a.repeats),'reference_repeat_count':len(b.repeats),
                    'observed_difference_ohms':complex_parts(witness).tolist(),
                    'model_difference_ohms':complex_parts(trial).tolist(),
                    'residual_ohms':complex_parts(delta).tolist(),
                } for a,b,pair,witness,trial,delta in zip(self.target,self.reference,self.pickups,self.values,estimate,actual)]}


def _source_key(row):
    if len(row.wired)==2:
        return canonical(row.wired)
    return (row.source,row.wired),1


def _lookup(rows):
    by_pattern=defaultdict(list)
    for row in rows:
        drive,orientation=_source_key(row)
        pickup,sense=canonical(row.pickup)
        by_pattern[(drive,pickup)].append((row,orientation,sense))
    return by_pattern


def _match(target,reference,role,minimum):
    source,left_band,left=target
    other,right_band,right=reference
    wanted=left.group(left_band,role={role},minimum=minimum)
    available=right.group(right_band,role={role},minimum=minimum)
    trace=_lookup(available)
    target_rows=[]
    reference_rows=[]
    observed=[]
    dynamic=[]
    current_target=[]
    current_ref=[]
    pickups=[]
    missed=[]
    extra=[]
    for row in wanted:
        drive,p=_source_key(row)
        pair,q=canonical(row.pickup)
        compatible=trace.get((drive,pair),())
        if compatible:
            reverse,back,sense=min(compatible,key=lambda result: result[0].standard)
            left_drive=p*row.drive
            right_drive=back*reverse.drive
            deviation=float(np.linalg.norm(left_drive-right_drive))
            if deviation<=.11:
                target_rows.append(row)
                reference_rows.append(reverse)
                current_target.append(left_drive)
                current_ref.append(right_drive)
                pickups.append(pair)
                observed.append(p*q*row.estimate-back*sense*reverse.estimate)
                dynamic.append(row.covariance+reverse.covariance)
                continue
        missed.append({'target_source':row.source,'pickup_index':list(row.pickup)})
    left_expected=set(_lookup(wanted))
    for (drive,pair),rows in trace.items():
        if (drive,pair) not in left_expected:
            extra.append({'reference_source':rows[0][0].source,'pickup_index':list(pair)})
    evidence={
        'target_archive':source.id,'target_band':source.bands[left_band].id,'target_fired_count':len(wanted),
        'reference_archive':other.id,'reference_band':other.bands[right_band].id,'reference_fired_count':len(available),
        'target_unpaired':missed,'reference_unpaired':extra,'selection_role':role,
    }
    if not target_rows:
        return None,evidence
    distribution=np.asarray(dynamic)
    matches=MatchedTransfer(tuple(target_rows),tuple(reference_rows),np.asarray(observed),distribution,
                            np.stack(current_target),np.stack(current_ref),np.stack(pickups),
                            np.linalg.inv(np.linalg.cholesky(distribution)))
    return matches,evidence|{'common_pair_count':len(matches.target)}


def _use_predictions(batch,state,blank):
    a=state.observations(batch.currents_target,batch.pickups)
    b=blank.observations(batch.currents_ref,batch.pickups)
    return a-b


def _receive_pair(target,reference,band,minimum):
    independent_visits(target,reference)
    shared_geometry(target,reference)
    other=matching_band(target,band,reference)
    first=(target,band,Acquisition(target))
    second=(reference,other,Acquisition(reference))
    training,checked=_match(first,second,'training',minimum)
    if training is None or len(training.target)<12 or len({row.source for row in training.target})<3:
        raise InputError('Only truly matched electrical changes can be recovered. At least twelve sensed pairs and three distinct captures must overlap.')
    if len(training.target)>1700:
        raise InputError('Choose a physical original with no more than 1700 matched training pairs at this band.')
    held,held_info=_match(first,second,'held',minimum)
    return training,checked,held,held_info,other


def _bound_changes(values,initial,options):
    count=len(initial)
    out=values.copy()
    out[:count]=np.clip(out[:count],options.real_low-initial.real,options.real_high-initial.real)
    if options.component=='complex':
        out[count:]=np.clip(out[count:],-initial.imag,options.imaginary_high-initial.imag)
    return out


def _grid(chamber,width,delta,signal,active):
    raster=chamber.raster(width)
    cover,supported=raster.from_cells(delta,active)
    strength,_=raster.from_cells(signal,active)
    return raster.public()|{'conductance_change_s':cover.real.tolist(),'susceptance_change_s':cover.imag.tolist(),
                            'support':supported.tolist(),'actual_reach_relative':strength.tolist()}


def _perimeter_effect(model,reference_state,batch,gamma,target_z):
    different=model.create(gamma,target_z)
    return _use_predictions(batch,different,reference_state)


def differential(target,reference,band,raw=None):
    options=SolveOptions.read(raw)
    if options.correlated:
        raise InputError('Independently matched changes use propagated pair covariance from both visits.')
    if options.only_sources is not None:
        raise InputError('The change image works from the full set of physically paired training excitations.')
    training,coverage,held,held_info,old_band=_receive_pair(target,reference,band,options.minimum_repeats)
    contact=read_source(target,band)
    prior_contact=read_source(reference,old_band)
    z=contact.checked()
    z0=prior_contact.checked()
    chamber=Chamber.from_archive(target)
    model=ElectrodeModel(chamber)
    mask=options.cells(chamber)
    width=options.raster_width
    certificate=reference.reference.gamma(reference.bands[old_band].physical_hz)
    shared=np.full(chamber.size,certificate,complex)
    reference_basis='Certified uniform sheet in a separate instrument acquisition.'
    if reference.manifest.get('sheet_role')!='certified_contact_calibration':
        shared=nonlinear(reference,old_band,raw).conductance
        reference_basis='Separately reconstructed nonuniform reference from its own training currents, contacts and voltage originals.'
    if options.component=='conductive-only':
        shared.imag=0.
    base=model.create(shared,z0)
    later=model.create(shared,z)
    contact_only=_use_predictions(training,later,base)
    complex_jac=later.sensitivity(training.currents_target,training.pickups)[:,mask]
    complex_requested=options.component=='complex'
    jac=training.design(np.hstack((complex_jac,1j*complex_jac)) if complex_requested else complex_jac)
    penalty=spatial_penalty(chamber,mask,2 if complex_requested else 1)
    strengths=np.linalg.norm(jac,axis=0)
    scale=max(float(np.median(strengths))*options.prior_strength,1e-8)
    deviation=np.zeros(jac.shape[1])
    log=[]
    count=int(mask.sum())
    def current_map(parameters):
        change=np.zeros(chamber.size,complex)
        change[mask]=parameters[:count]+(1j*parameters[count:] if complex_requested else 0.)
        candidate=model.create(shared+change,z)
        predicted=_use_predictions(training,candidate,base)
        residual=training.whiten(training.values-predicted)
        ridge=scale*(penalty@parameters)
        cost=np.sum(32*(np.sqrt(1+(residual/4)**2)-1))+ridge@ridge
        return candidate,change,residual,cost

    field,delta,residual,cost=current_map(deviation)
    for k in range(options.iterations):
        if k:
            complex_jac=field.sensitivity(training.currents_target,training.pickups)[:,mask]
            jac=training.design(np.hstack((complex_jac,1j*complex_jac)) if complex_requested else complex_jac)
        weight=huber_weights(residual,4.)
        used=linear_step(jac*weight[:,None],penalty,scale,np.r_[residual*weight,-scale*(penalty@deviation)])
        improvement=False
        for amount in (1.,.5,.25,.125,.0625):
            next_parameter=_bound_changes(deviation+amount*used,shared[mask],options)
            candidate,new_delta,after_residual,after_cost=current_map(next_parameter)
            if after_cost<cost:
                improvement=True
                deviation,field,delta,residual,cost=next_parameter,candidate,new_delta,after_residual,after_cost
                break
        log.append({'pass':k+1,'physical_whitened_RMS':float(np.sqrt(np.mean(residual**2))),
                    'physical_correction_step_s':float(np.linalg.norm(used)),
                    'accepted_scale':amount if improvement else None})
        if not improvement or np.linalg.norm(used)<1e-5:
            break
    signal=np.zeros(chamber.size)
    signal[mask]=strengths[:count]/max(float(np.percentile(strengths[:count],90)),1e-12)
    fit=_use_predictions(training,field,base)
    checks={'status':'no independent paired held data','coverage':held_info}
    if held is not None:
        held_forecast=_use_predictions(held,field,base)
        checks=held.results(held_forecast)|{'coverage':held_info}
        checks['status']=('consistent with independent paired holdout' if checks['normalized_residual_RMS']<=3.5
                          else 'paired holdout has resolved electrical disagreement')
    return {'method':'independently matched, covariance-whitened change with physical nonlinear updates',
            'frequency':target.bands[band].public(),'target_id':target.id,'reference_id':reference.id,
            'target_contact':contact.public(target.electrodes),'reference_contact':prior_contact.public(reference.electrodes),
            'training_matches':coverage,'actual_contact_only_RMS_ohms':float(np.sqrt(np.mean(abs(contact_only)**2))),
            'raw_observed_difference_RMS_ohms':float(np.sqrt(np.mean(abs(training.values)**2))),
            'blank_model_comparison':training.results(contact_only),'resolved_model_comparison':training.results(fit),
            'independent_held':checks,'step_log':log,'parameters':options.public(),
            'raster':_grid(chamber,width,delta,signal,mask),
            'physical_triangle_change_s':complex_parts(delta).tolist(),'physical_triangle_support':mask.tolist(),
            'conductance_change_range_s':[float(delta[mask].real.min()),float(delta[mask].real.max())],
            'susceptance_change_range_s':[float(delta[mask].imag.min()),float(delta[mask].imag.max())],
            'reference_basis':reference_basis,
            'limitations':'Large sheet changes can leave visible held nonlinear residual. Regions missing from the paired training rows remain weakly supported.'}
