"""Check a uniform reference coupon against actual held electrical excitations."""

from dataclasses import dataclass

import numpy as np
from scipy.optimize import least_squares

from .contact import read_source
from .electrical import Acquisition
from .fem import ElectrodeModel, complex_parts
from .topology import Chamber
from .units import InputError, real


@dataclass(frozen=True)
class UniformFit:
    model: ElectrodeModel
    contact: object
    training: object

    def at(self,values,batch):
        gamma=values[0]+1j*values[1]
        state=self.model.create(gamma,self.contact.checked())
        forecast=state.observations(batch.currents,batch.pairs)
        derivatives=state.sensitivity(batch.currents,batch.pairs).sum(axis=1)
        return forecast,np.column_stack((derivatives,1j*derivatives))

    def residual(self,values):
        forecast,_=self.at(values,self.training)
        return self.training.real_whiten(forecast-self.training.values)

    def jac(self,values):
        _,linearized=self.at(values,self.training)
        return self.training.real_whiten_jacobian(linearized)

    def diagnosis(self,values,batch):
        expected,_=self.at(values,batch)
        return batch.diagnostics(expected)

    def physical_variance(self,choice):
        derivative=self.jac(choice)
        residual=self.residual(choice)
        covariance=np.linalg.pinv(derivative.T@derivative,hermitian=True)
        variance=max(float(np.dot(residual,residual)/max(1,len(residual)-len(choice))),1.)
        return covariance*variance


def _area_current_spread(chamber,state,held):
    observed=np.unique(held.currents,axis=0)
    density=np.linalg.norm(state.solve(observed).sheet_current,axis=-1)
    averages=np.average(density,axis=1,weights=chamber.area)
    medians=np.median(density,axis=1)
    return {'physically_observed_source_count':len(observed),
            'range_current_density_rms_a_per_mm':[float(v) for v in (averages.min(),averages.max())],
            'median_held_current_density_a_per_mm':float(np.median(medians)),
            'area_fraction_with_current_below_half_source_median':float(np.mean(
                np.average(density<medians[:,None]*.5,axis=1,weights=chamber.area)))}


def reference_coupon(archive,band,tolerance=.018,contact_test=3.5):
    standard=real(tolerance,'Reference comparison tolerance in S per square',1e-6,1000.)
    held_limit=real(contact_test,'Maximum held coupon standard error',1.,20.)
    if archive.manifest.get('sheet_role')!='certified_contact_calibration':
        raise InputError('Uniform coupon verification requires a separately certified material reference.')
    same=Acquisition(archive)
    config=Chamber.from_archive(archive)
    model=ElectrodeModel(config)
    contact=read_source(archive,band)
    fit=same.batch(band,role={'training'},correlated=True)
    held=same.batch(band,role={'held'},correlated=True)
    if len({row.source for row in held.rows})<2:
        raise InputError('A coupon check requires two physically independent held excitation patterns.')
    solve=UniformFit(model,contact,fit)
    freq=archive.bands[band]
    wanted=archive.reference.gamma(freq.physical_hz)
    seed=complex_parts(wanted)
    optimum=least_squares(solve.residual,seed,jac=solve.jac,bounds=([1e-7,0.],[1e5,1e5]),max_nfev=22)
    value=np.asarray(optimum.x)
    resolved=value[0]+1j*value[1]
    covariance=solve.physical_variance(value)
    radius=np.sqrt(np.maximum(np.diag(covariance),0))
    expected0=solve.diagnosis(seed,held)
    expected1=solve.diagnosis(value,held)
    adjusted=np.abs(value-seed)+2*radius
    accepted=bool((adjusted<=standard).all() and expected1['whitened_RMS_per_component']<=held_limit)
    thickness=archive.reference.slab_thickness_mm/1000.
    result={'qualification':'verified within measured tolerance' if accepted else 'coupon evidence contradicts or exceeds the certified tolerance',
            'physical_frequency':freq.public(),'sheet_thickness_mm':archive.reference.slab_thickness_mm,
            'certified_real_imag_s_per_square':seed.tolist(),'measured_real_imag_s_per_square':value.tolist(),
            'measured_uniform_real_imag_s_per_meter':(value/thickness).tolist(),'independent_error_covariance_s2':covariance.tolist(),
            'uniform_material_fit_uncertainty_s':radius.tolist(),'single_frequency_comparison_bound_s':standard,
            'held_electrical_std_cutoff':held_limit,'uncertainty_expanded_material_difference_s':adjusted.tolist(),
            'held_original_prediction':expected0,'held_fitted_prediction':expected1,'calibration_evaluations':int(optimum.nfev),
            'independent_current_density':_area_current_spread(config,model.create(resolved,solve.contact.checked()),held),
            'condition':'This check uses a uniform passive material certificate, measured finite boundary contact and held actual currents.'}
    return result
