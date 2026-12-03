"""Measured reach and spatial resolution of finite-electrode observations."""

import numpy as np
from scipy.linalg import cho_factor, cho_solve
from scipy.spatial.distance import cdist

from .contact import contact_source
from .electrical import Acquisition
from .fem import ElectrodeModel, complex_parts
from .flux import boundary_flux_report
from .inverse import SolveOptions, build_state, linear_step
from .topology import Chamber
from .units import InputError, choose, integral, real


def image_cells(chamber,values,width,support=None):
    raster=chamber.raster(width)
    pixels,covered=raster.from_cells(values,support)
    return raster.public()|{'image':pixels.tolist(),'support':covered.tolist()}


def field_report(archive,band,shot,width,component='amplitude',reuse=None):
    value=choose(component,'Physical field display component',('amplitude','in-phase','quadrature'))
    chamber=Chamber.from_archive(archive)
    model=ElectrodeModel(chamber)
    actual=Acquisition(archive).repetitions(band,shot)
    valid=actual.accepted
    if valid.sum()<2:
        raise InputError('The selected field needs at least two physically supported actual current phasors.')
    source=actual.unit_current[valid].mean(axis=0)
    contact=contact_source(archive,band,reuse)
    rule=model.create(archive.reference.gamma(archive.bands[band].physical_hz),contact.checked())
    fields=rule.solve(source)
    mode={'amplitude':np.abs,'in-phase':np.real,'quadrature':np.imag}[value]
    raster=chamber.raster(width)
    pixels,support=raster.from_nodes(mode(fields.nodes),chamber.cells)
    density=np.linalg.norm(fields.sheet_current,axis=1)
    estimated,_=raster.from_cells(density)
    flux_x,flux_y=fields.sheet_current.real.T
    condition=np.sqrt((flux_x**2+flux_y**2))
    actual_indices=np.flatnonzero(valid)
    return {
        'frequency':archive.bands[band].public(),'source':archive.drives[shot].public(),
        'contacts':contact.public(archive.electrodes),'component':value,
        'potential_image':raster.public()|{'image':pixels.tolist(),'support':support.tolist(),'unit':'volts per 1 A input'},
        'density_image':raster.public()|{'image':estimated.tolist(),'support':support.tolist(),'unit':'A/mm per 1 A input'},
        'actual_support_repetitions':actual_indices.tolist(),'terminal_currents':complex_parts(source).tolist(),
        'model_contact_currents':complex_parts(fields.contacts).tolist(),'maximum_current_closure_a':fields.circuit_error,
        'footprint':[{'xy_mm':point.tolist(),'current_in_phase_a_per_mm':vec.tolist(),
                      'current_magnitude_a_per_mm':float(norm)}
                     for point,vec,norm in zip(chamber.centers,fields.sheet_current.real,condition)],
        'complex_power':rule.power_budget(source),
        'finite_boundary_flux':boundary_flux_report(archive,chamber,fields,contact,actual),
        'source_band_reference_gamma_s':complex_parts(archive.reference.gamma(archive.bands[band].physical_hz)).tolist(),
        'mesh_summary':chamber.public(archive.electrodes),
    }


def _resolve_target(chamber,active,target):
    offset=np.linalg.norm(chamber.centers-target,axis=1)
    selected=int(np.argmin(offset))
    if not active[selected]:
        from_roi=np.flatnonzero(active)
        best=from_roi[int(np.argmin(offset[from_roi]))]
        raise InputError(f'The requested point is outside active surveyed image support. Nearest eligible center is {chamber.centers[best].tolist()} mm.')
    potential=chamber.vertices[chamber.cells[selected]]
    extent=np.max(np.linalg.norm(potential-chamber.centers[selected],axis=1))
    if offset[selected]>extent*1.25:
        raise InputError('The requested physical point is not inside the supported conductor image.')
    return selected


def _kernel_summary(chamber,active,kernel,cell_index):
    dist=np.linalg.norm(chamber.centers-chamber.centers[cell_index],axis=1)
    near=chamber.centers[active]
    area=chamber.area[active]
    body=abs(kernel[active])
    choice=np.argmax(body)
    pruned=body>=body.max()*.5
    absolute_integral=np.dot(body,area)
    peak_index=np.flatnonzero(active)[choice]
    centroid=np.einsum('i,ij->j',body*area,near)/max(absolute_integral,1e-30)
    effective_area=float(area[pruned].sum())
    return {
        'value_at_application_cell':float(kernel[cell_index]),
        'peak_estimated_center_mm':chamber.centers[peak_index].tolist(),
        'offset_to_peak_mm':float(dist[peak_index]),
        'absolute_kernel_centroid_mm':centroid.tolist(),
        'half_peak_area_mm2':effective_area,
        'area_equivalent_half_peak_diameter_mm':float(2*np.sqrt(effective_area/np.pi)),
        'absolute_response_outside_12_mm_fraction':float(np.dot(body[dist[active]>12],area[dist[active]>12])/max(absolute_integral,1e-30)),
    }


def _posterior_local(state,index):
    source=state.original_jacobian
    prior=state.penalty
    reg=state.regularization
    coordinate=np.zeros(source.shape[1])
    coordinate[index]=1.
    whiten_kernel=linear_step(source,prior,reg,np.r_[source[:,index],np.zeros(prior.shape[0])])
    err=np.full(3,np.nan)
    if source.shape[1]<=1060:
        form=source.T@source+reg**2*(prior.T@prior).toarray()
        n=len(form)
        form.flat[::n+1]+=max(np.median(np.diag(form))*1e-11,1e-14)
        point_dual=cho_solve(cho_factor(form,check_finite=False),coordinate,check_finite=False)
        err[0]=float(np.linalg.norm(source@point_dual))
        err[1]=float(reg*np.linalg.norm(prior@point_dual))
        err[2]=float(point_dual[index])
    return whiten_kernel,err


def resolution(archive,band,opts,target_x,target_y,component,with_return=True):
    params=SolveOptions.read(opts)
    state,_=build_state(archive,band,params)
    point=np.array([real(target_x,'Surveyed target x in mm',-1e5,1e5),real(target_y,'Surveyed target y in mm',-1e5,1e5)])
    mode=choose(component,'Injected material contrast',('conductance','susceptance'))
    if mode=='susceptance' and not state.supports_reactive:
        raise InputError('Susceptance reach needs the electrical complex image model enabled.')
    chamber=state.model.chamber
    focus=_resolve_target(chamber,state.active,point)
    included=np.flatnonzero(state.active)
    index=int(np.searchsorted(included,focus))+(state.count if mode=='susceptance' else 0)
    transfer_column=state.original_jacobian[:,index]
    base={'applied_target':point.tolist(),'application_cell_center_mm':chamber.centers[focus].tolist(),
          'supported_application_cell_index':focus,'actual_frequency':archive.bands[band].public(),
          'training_sources':sorted({row.source for row in state.transfer.rows}),
          'target_component':mode,'unit_whitened_transfer_norm':float(np.linalg.norm(transfer_column)),
          'effective_prior_weight':state.regularization,'row_count':len(state.transfer.rows)}
    columns=np.linalg.norm(state.original_jacobian[:,:state.count],axis=0)
    data=np.zeros(chamber.size)
    scale=max(float(np.percentile(columns,90)),1e-20)
    data[state.active]=columns/scale
    base['available_source_reach']=image_cells(chamber,data,params.raster_width,state.active)
    if not with_return:
        return base
    coefficient,localsigma=_posterior_local(state,index)
    kernel=np.zeros(chamber.size)
    other=np.zeros(chamber.size)
    if mode=='susceptance':
        kernel[state.active]=coefficient[state.count:]
        other[state.active]=coefficient[:state.count]
    else:
        kernel[state.active]=coefficient[:state.count]
        if state.supports_reactive:
            other[state.active]=coefficient[state.count:]
    return base|{
        'linear_resolution_kernel':image_cells(chamber,kernel,params.raster_width,state.active),
        'cross_component_leakage':image_cells(chamber,other,params.raster_width,state.active),
        'spatial_result':_kernel_summary(chamber,state.active,kernel,focus),
        'independent_noise_std_s':float(localsigma[0]) if np.isfinite(localsigma[0]) else None,
        'prior_case_std_s':float(localsigma[1]) if np.isfinite(localsigma[1]) else None,
        'inverse_hessian_at_focus_s2':float(localsigma[2]) if np.isfinite(localsigma[2]) else None,
        'calculation_basis':'Linearized resolution at the certified reference and the selected real training source set. Off-image areas have no data.',
    }


def local_conditioning(archive,band,points,opts=None):
    if not isinstance(points,list) or not 1<=len(points)<=12:
        raise InputError('Choose one to twelve actual coordinate pairs for local conditioning.')
    policy=SolveOptions.read(opts)
    state,_=build_state(archive,band,policy)
    valid=[]
    chamber=state.model.chamber
    for number,point in enumerate(points):
        if not isinstance(point,list) or len(point)!=2:
            raise InputError('Each measurement site needs paired physical x/y coordinates.')
        xy=np.array([real(item,f'Condition site {number+1} coordinate',-1e5,1e5) for item in point])
        valid.append(_resolve_target(chamber,state.active,xy))
    if len(set(valid))!=len(valid):
        raise InputError('Conditioning seeds must touch distinct physical cells.')
    named=tuple(np.where(state.active)[0].tolist().index(i) for i in valid)
    jac=state.original_jacobian[:,named]
    information=jac.T@jac
    singular=np.linalg.svd(jac,compute_uv=False)
    scales=np.sqrt(np.diag(information))
    normalized=information/np.maximum(np.outer(scales,scales),1e-20)
    distance=cdist(chamber.centers[valid],chamber.centers[valid])
    status='separable at linearization' if singular[-1]>max(singular[0]*1e-5,1e-7) else 'rank insufficient for those sites'
    return {'status':status,'sites_mm':chamber.centers[valid].tolist(),'distance_mm':distance.tolist(),
            'observation_correlations':normalized.tolist(),'whitened_design_singular_values':singular.tolist(),
            'local_noise_bound_s':np.sqrt(np.diag(np.linalg.pinv(information,hermitian=True))).tolist(),
            'actual_source_ids':sorted({r.source for r in state.transfer.rows})}


def adjoint_check(archive,band,opts,position,change=.0001):
    policy=SolveOptions.read(opts)
    state,_=build_state(archive,band,policy)
    point=np.asarray(position)
    if point.shape!=(2,) or not np.isfinite(point).all():
        raise InputError('Adjoint check needs one actual finite coordinate pair in mm.')
    physical=real(change,'Finite perturbation in S per square',1e-7,.04)
    index=_resolve_target(state.model.chamber,state.active,point)
    gamma=state.seed.copy()
    gamma[index]+=physical
    uphill=state.model.create(gamma,state.contact.checked()).observations(state.transfer.currents,state.transfer.pairs)
    gamma[index]-=2*physical
    downhill=state.model.create(gamma,state.contact.checked()).observations(state.transfer.currents,state.transfer.pairs)
    finite=(uphill-downhill)/(2*physical)
    expected=state.model.create(state.seed,state.contact.checked()).sensitivity(state.transfer.currents,state.transfer.pairs)[:,index]
    diff=finite-expected
    return {'physical_perturbation_s':physical,'cell_midpoint_mm':state.model.chamber.centers[index].tolist(),
            'observation_count':len(expected),'relative_adjoint_error':float(np.linalg.norm(diff)/max(np.linalg.norm(finite),1e-20)),
            'largest_absolute_error_ohm_per_s':float(np.max(np.abs(diff))),
            'first_actual_pair':{'analytical_complex_ohm_per_s':complex_parts(expected[0]).tolist(),
                                 'finite_complex_ohm_per_s':complex_parts(finite[0]).tolist()}}
