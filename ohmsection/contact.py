"""Independent reference measurements and contact calibration on a certified blank."""

from dataclasses import dataclass

import numpy as np
from scipy.optimize import least_squares

from .electrical import Acquisition
from .fem import ElectrodeModel, complex_parts, from_parts
from .topology import Chamber
from .units import InputError, real


@dataclass(frozen=True)
class ContactSource:
    impedance: np.ndarray
    uncertainty: np.ndarray
    support: np.ndarray
    archive: str
    band_id: str
    measured_hz: float
    basis: str

    def checked(self):
        if not self.support.all():
            missing=np.flatnonzero(~self.support)+1
            raise InputError('The full finite-contact model needs independent contact support on terminals '
                             +', '.join(str(i) for i in missing)+'.')
        return self.impedance

    def public(self,terminals):
        return {
            'source_archive_id':self.archive,'frequency_id':self.band_id,'actual_hz':self.measured_hz,'evidence_basis':self.basis,
            'physical_terminal_contacts':[{
                'electrode':name,'source_supported':bool(keep),
                'actual_ohm_mm':complex_parts(z).tolist() if keep else None,
                'standard_ohm_mm':float(sigma) if keep else None,
            } for name,keep,z,sigma in zip(terminals,self.support,self.impedance,self.uncertainty)]
        }


def read_source(archive,band):
    actual=archive.bands[band]
    return ContactSource(from_parts(archive.arrays['contact_iq'][band]),archive.arrays['contact_sigma'][band],
                         archive.arrays['contact_support'][band],archive.id,actual.id,actual.physical_hz,
                         'Independent terminal contact phasor measurement at this frequency.')


def matching_band(target,band,reference):
    expected=target.bands[band].physical_hz
    for index,item in enumerate(reference.bands):
        if abs(expected-item.physical_hz)<=max(1e-8*expected,1e-7):
            return index
    raise InputError(f'The independent original lacks the actual measurement at {expected:g} Hz.')


def shared_geometry(primary,secondary):
    if primary.datum!=secondary.datum or primary.geometry_hash!=secondary.geometry_hash or primary.electrodes!=secondary.electrodes:
        raise InputError('These originals do not share one verified chamber survey, finite terminal footprint and label order.')


def independent_visits(primary,secondary):
    if primary.id==secondary.id or primary.visit==secondary.visit:
        raise InputError('An independent return must come from a separately recorded visit.')
    if np.array_equal(primary.arrays['voltage_iq'],secondary.arrays['voltage_iq']) or np.array_equal(
            primary.arrays['clocks_s'],secondary.arrays['clocks_s']):
        raise InputError('The apparent second visit reuses physical voltage words or the acquisition clocks.')


def _field_information(model,batch,conductance,impedance):
    state=model.create(conductance,impedance)
    response=state.observations(batch.currents,batch.pairs)
    jacobian=state.contact_sensitivity(batch.currents,batch.pairs)
    return response,jacobian


def _chi(transfer,model,gamma,z):
    target=model.create(gamma,z).observations(transfer.currents,transfer.pairs)
    return transfer.diagnostics(target)


def contact_fit(archive,band,trust=1.0,maximum_evaluations=16):
    """When the sheet was independently certified, contact fitting may use driven drops."""
    trust=real(trust,'Independent contact check strength',.2,10.)
    read=read_source(archive,band)
    if archive.manifest.get('sheet_role')!='certified_contact_calibration':
        raise InputError('Contact calibration needs an independently certified uniform sheet acquisition.')
    chamber=Chamber.from_archive(archive)
    model=ElectrodeModel(chamber)
    all_contacts=read.checked()
    g=archive.reference.gamma(read.measured_hz)
    observed=Acquisition(archive)
    rows=observed.batch(band,role={'training'},drive_pickup=True)
    held=observed.batch(band,role={'held'},drive_pickup=True)
    uncertainty=np.maximum(read.uncertainty,1e-8)
    count=len(archive.electrodes)
    prior=complex_parts(all_contacts).T.reshape(-1)
    normal=np.tile(uncertainty,2)
    ll=np.r_[np.maximum(prior[:count]-12*normal[:count],1e-7),prior[count:]-12*normal[count:]]
    uu=prior+12*normal
    last={}
    def trial(value):
        if 'value' in last and np.array_equal(last['value'],value):
            return last['result']
        impedance=value[:count]+1j*value[count:]
        newer=_field_information(model,rows,g,impedance)
        last.update(value=value.copy(),result=newer)
        return newer
    def residual(value):
        calculation,_=trial(value)
        physical=rows.real_whiten(calculation-rows.values)
        return np.r_[physical,(value-prior)/normal*trust]
    def derivative(value):
        _,jacobian=trial(value)
        both=np.concatenate((jacobian,1j*jacobian),axis=1)
        return np.vstack((rows.real_whiten_jacobian(both),np.diag(trust/normal)))
    optimum=least_squares(residual,prior,jac=derivative,bounds=(ll,uu),method='trf',
                          ftol=1e-7,xtol=1e-7,gtol=1e-7,max_nfev=maximum_evaluations,x_scale=normal)
    finite=optimum.x[:count]+1j*optimum.x[count:]
    effective=derivative(optimum.x)
    diagonal=np.diag(np.linalg.pinv(effective.T@effective,hermitian=True))
    combined=np.sqrt(np.maximum((diagonal[:count]+diagonal[count:])/2,0))
    declared=ContactSource(finite,combined,read.support,archive.id,read.band_id,read.measured_hz,
                           'Uniform certified sheet, independently measured contacts, training pickups and untouched held excitation.')
    original=_chi(held,model,g,all_contacts)
    repaired=_chi(held,model,g,finite)
    return {
        'frequency':archive.bands[band].public(),'geometry_sha256':archive.geometry_hash,
        'certified_sheet_real_imag_s':complex_parts(g).tolist(),'starts_with':read.public(archive.electrodes),
        'contact_result':declared.public(archive.electrodes),
        'initial_held_error':original,'calibrated_held_error':repaired,
        'fit_observation_count':len(rows.rows),'calibration_evaluations':int(optimum.nfev),
        'normal_rank':int(np.linalg.matrix_rank(effective)),
        'weighted_training_RMS':float(np.sqrt(np.mean(residual(optimum.x)**2))),
        'adopted':bool(repaired['whitened_RMS_per_component']<=3.5 and
                       repaired['whitened_RMS_per_component']<=original['whitened_RMS_per_component']*1.09),
    }


def contact_source(target,band,reuse=None):
    original=read_source(target,band)
    if reuse is None:
        return original
    shared_geometry(target,reuse)
    independent_visits(target,reuse)
    i=matching_band(target,band,reuse)
    if reuse.manifest.get('sheet_role')!='certified_contact_calibration':
        raise InputError('Only a separate uniform certified reference may establish externally transferred contact calibration.')
    if original.support.all():
        candidate=read_source(reuse,i)
        both=original.support&candidate.support
        residual=np.abs(original.impedance[both]-candidate.impedance[both])
        joint=np.hypot(original.uncertainty[both],candidate.uncertainty[both])
        if np.any(residual>5*joint):
            raise InputError('The target contact measurements disagree with transferred calibration beyond its physical uncertainty.')
    verified=contact_fit(reuse,i)
    if not verified['adopted']:
        raise InputError('The independent contact calibration failed the untouched reference excitations.')
    data=verified['contact_result']['physical_terminal_contacts']
    return ContactSource(from_parts(np.asarray([line['actual_ohm_mm'] for line in data])),
                         np.asarray([line['standard_ohm_mm'] for line in data]),np.ones(len(data),bool),
                         reuse.id,reuse.bands[i].id,reuse.bands[i].physical_hz,verified['contact_result']['evidence_basis'])


def terminal_balance(model,gamma,measured_contact,current):
    state=model.create(gamma,measured_contact.checked())
    return state.solve(current),state.power_budget(current)
