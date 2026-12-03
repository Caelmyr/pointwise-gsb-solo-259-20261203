"""Propagate independently measured terminal contact errors into image uncertainty."""

from dataclasses import dataclass

import numpy as np
from scipy.linalg import cho_factor, cho_solve

from .contact import read_source
from .electrical import Acquisition, TransferBatch
from .fem import complex_parts
from .inverse import SolveOptions, build_state, nonlinear
from .units import InputError, choose, integral, real


@dataclass(frozen=True)
class Contribution:
    electrode: str
    jacobian_I: np.ndarray
    jacobian_Q: np.ndarray
    measurement_std: float

    @property
    def expected_response(self):
        return self.measurement_std*np.sqrt(self.jacobian_I**2+self.jacobian_Q**2)


def _plant(obs,potential,standard):
    measured=potential.contact_sensitivity(obs.currents,obs.pairs)
    physical=np.concatenate((measured,1j*measured),axis=1)
    w=obs.real_whiten_jacobian(physical)
    count=len(standard)
    factors=w*np.tile(standard,2)
    return measured,factors


def _uncertainty_index(chamber,cells,factors,amount):
    if amount<=0:
        raise InputError('An uncertainty report requires positive independently measured contact uncertainty.')
    base=chamber.area[cells]
    sigmas=np.sqrt(np.sum(factors[:len(base)]**2,axis=1))
    physical=float(np.sqrt(np.average(sigmas**2,weights=base)))
    return sigmas,physical


def _standardization(state,change_sigma):
    minimum=np.maximum(state.contact.uncertainty*change_sigma,1e-10)
    if np.max(minimum/state.contact.impedance.real)>.5:
        raise InputError('The independent contact uncertainty is large enough to cross the passive range. Linear error propagation is unsupported.')
    return minimum


def _hessian_response(design,penalty,weight,contact):
    dim=design.shape[1]
    if dim>1550:
        raise InputError('Contact uncertainty propagation supports up to 1550 active real-valued reconstruction coefficients.')
    information=design.T@design+(penalty.T@penalty).toarray()*weight**2
    information.flat[::dim+1]+=max(1e-14,float(np.median(np.diag(information)))*1e-11)
    stable=cho_factor(information,check_finite=False)
    return cho_solve(stable,design.T@contact,check_finite=False)


def _contact_checks(obs,potential,prediction,standard):
    old=obs.diagnostics(prediction)
    jac=potential.contact_sensitivity(obs.currents,obs.pairs)
    changed=abs(jac)*standard[None,:]
    error=np.sqrt(2*np.sum(changed**2,axis=1))
    return {'held_prediction_RMS_ohms':old['complex_RMS_ohms'],
            'independent_contact_standard_error_rms_ohms':float(np.sqrt(np.mean(error**2))),
            'independent_contact_standard_error_max_ohms':float(np.max(error)),
            'held_row_count':len(obs.rows),'held_source_ids':sorted({row.source for row in obs.rows}),
            'contacts_with_highest_held_influence_indices':np.argsort(np.linalg.norm(changed,axis=0))[-5:][::-1].tolist()}


def _coverage_map(chamber,active,component,values,width):
    destination=np.zeros(chamber.size)
    destination[active]=values
    raster=chamber.raster(width)
    covered,support=raster.from_cells(destination,active)
    return raster.public()|{'image':covered.tolist(),'support':support.tolist(),'quantity':component,'unit':'S per square, first-order 1σ'}


def uncertainty_contact(archive,band,raw=None,level=.95,model_basis='estimated'):
    settings=SolveOptions.read(raw)
    confidence=real(level,'Contact uncertainty central interval probability',.3,.999)
    chosen=choose(model_basis,'Reference sheet for contact uncertainty',('certified blank','estimated'))
    state,electrical=build_state(archive,band,settings)
    if chosen=='estimated':
        reconstruction=nonlinear(archive,band,raw)
        gamma=reconstruction.conductance
    else:
        gamma=state.seed
    chamber=state.model.chamber
    measured=state.contact.checked()
    own=state.model.create(gamma,measured)
    core=state.transfer
    design=state.jacobian(own)
    errors=_standardization(state,1.)
    raw_contacts,raw_design=_plant(core,own,errors)
    influence=_hessian_response(design,state.penalty,state.regularization,raw_design)
    contacts=len(measured)
    portion=[]
    for term,name in enumerate(archive.electrodes):
        conductivity=influence[:state.count,[term,term+contacts]]
        component=Contribution(name,conductivity[:,0]/errors[term],conductivity[:,1]/errors[term],errors[term])
        expected=component.expected_response
        portion.append({'electrode':name,'contact_ohm_mm':complex_parts(measured[term]).tolist(),
                        'original_independent_standard_error_ohm_mm':float(errors[term]),
                        'training_impact_ohm_per_measured_contact_sigma':float(np.sqrt(np.mean(abs(raw_contacts[:,term]*errors[term])**2))),
                        'predicted_peak_conductivity_noise_s':float(expected.max()),
                        'area_weighted_conductivity_noise_s':float(np.sqrt(np.average(expected**2,weights=chamber.area[state.active]))),
                        'normalized_source_observation_change':float(np.linalg.norm(raw_design[:,[term,term+contacts]]))})
    portion.sort(key=lambda item:item['area_weighted_conductivity_noise_s'],reverse=True)
    norm,average=_uncertainty_index(chamber,state.active,influence,len(errors))
    from scipy.special import ndtri
    coverage_scale=float(ndtri((1+confidence)/2))
    heat=_coverage_map(chamber,state.active,'conductivity due to independently measured terminal contacts',norm,settings.raster_width)
    protected=electrical.group(band,role={'held'},minimum=settings.minimum_repeats)
    if protected:
        holdout=TransferBatch.create(protected,settings.correlated)
        values=own.observations(holdout.currents,holdout.pairs)
        hold=_contact_checks(holdout,own,values,errors)
    else:
        hold={'status':'no physically independent held source support'}
    report={'image_uncertainty':heat,'physical_frequency':archive.bands[band].public(),'conductivity_reference_basis':chosen,
            'contact_shape_sensitivity':portion,'contact_only_area_weighted_one_sigma_s':average,
            'confidence_probability':confidence,'confidence_scale_sigma':coverage_scale,
            'maximum_conductivity_margin_s':float(coverage_scale*norm.max()),
            'independent_held_contact_influence':hold,
            'scope':'First-order propagation of directly measured terminal contact uncertainty. Excludes material prior error and unresolved interior variation.'}
    if state.supports_reactive:
        reactive=np.linalg.norm(influence[state.count:],axis=1)
        report['reactive_uncertainty']=_coverage_map(chamber,state.active,'susceptance due to terminal contact uncertainty',reactive,settings.raster_width)
        report['reactive_median_one_sigma_s']=float(np.median(reactive))
    return report


def terminal_sweep(archive,band,shot,terminal,sigma_step=.5):
    amount=real(sigma_step,'Physical terminal error in independent measurement standard deviations',.05,4.)
    index=integral(terminal,'Electrode index to perturb',0,len(archive.electrodes)-1)
    original=read_source(archive,band)
    affected=original.checked()
    from .fem import ElectrodeModel
    from .topology import Chamber
    model=ElectrodeModel(Chamber.from_archive(archive))
    gamma=archive.reference.gamma(archive.bands[band].physical_hz)
    inputs=Acquisition(archive).rows(band,shot)
    if not inputs:
        raise InputError('The selected original lacks supported four-terminal pickup for this contact check.')
    transfer=TransferBatch.create(inputs)
    formal=model.create(gamma,affected)
    baseline=formal.observations(transfer.currents,transfer.pairs)
    native_step=amount*original.uncertainty[index]
    if affected[index].real<=native_step:
        raise InputError('The selected terminal swing crosses the measured contact positivity domain.')
    reports=[]
    for factor in (1.,1j):
        tested=affected.copy()
        tested[index]+=factor*native_step
        up=model.create(gamma,tested).observations(transfer.currents,transfer.pairs)
        tested[index]-=2*factor*native_step
        low=model.create(gamma,tested).observations(transfer.currents,transfer.pairs)
        numerical=(up-low)/(2*native_step)
        predicted=formal.contact_sensitivity(transfer.currents,transfer.pairs)[:,index]*factor
        if not np.linalg.norm(numerical):
            derivative_agreement=None
        else:
            derivative_agreement=float(np.linalg.norm(numerical-predicted)/np.linalg.norm(numerical))
        reports.append({'physical_contact_component':'real' if factor==1. else 'quadrature',
                        'relative_model_derivative_error':derivative_agreement,
                        'pair_sensitivity_ohm_per_ohm_mm':complex_parts(numerical).tolist(),
                        'largest_held_plus_minus_contact_deviation_ohm':float(max(abs(up-baseline).max(),abs(low-baseline).max()))})
    return {'terminal':archive.electrodes[index],'actual_frequency_hz':archive.bands[band].physical_hz,
            'actual_source':archive.drives[shot].id,'contact_perturbation_ohm_mm':float(native_step),'checks':reports}
