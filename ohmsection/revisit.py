"""Independent re-observation, cross-prediction and physical repeatability images."""
from dataclasses import dataclass

import numpy as np
from scipy.ndimage import label as label_islands

from .contact import independent_visits, matching_band, read_source, shared_geometry
from .electrical import Acquisition
from .fem import ElectrodeModel, complex_parts
from .inverse import SolveOptions, nonlinear
from .units import InputError, real


@dataclass(frozen=True)
class Adoption:
    same_sheet_limit: float
    reach_minimum: float
    cross_noise_limit: float
    retain_region: dict

    @classmethod
    def create(cls,archive,values):
        values=values or {}
        return cls(real(values.get('local_difference_s',.16),'Maximum map difference in siemens per square',.001,50.),
                   real(values.get('min_relative_reach',.13),'Minimum relative electrical source reach',0.,.95),
                   real(values.get('cross_standard_error',4.5),'Maximum independent standardized prediction error',1.,12.),
                   {'geometry':archive.geometry_hash,'datum':archive.datum})


def cross_forecast(model,gamma,archive,band,options):
    field=model.create(gamma,read_source(archive,band).checked())
    electrical=Acquisition(archive)
    batch=electrical.batch(band,role={'held'},minimum=options.minimum_repeats,correlated=options.correlated)
    if len({one.source for one in batch.rows})<2:
        raise InputError('A return certificate requires at least two actually unused excitations in each visit.')
    values=field.observations(batch.currents,batch.pairs)
    return batch.diagnostics(values)|{'actual_holdout_source_ids':sorted({one.source for one in batch.rows}),
                                      'independent_receiver_archive':archive.id,
                                      'physical_receiver_contacts':read_source(archive,band).public(archive.electrodes)}


def _flagged_zones(raster,delta,support,threshold):
    data,view=raster.from_cells(delta,support)
    sign=np.sign(data)
    components=[]
    dx=(raster.x[-1]-raster.x[0])/(len(raster.x)-1)
    dy=(raster.y[-1]-raster.y[0])/(len(raster.y)-1)
    for direction in (-1,1):
        mask=sign==direction
        labels,n=label_islands(view & mask & (abs(data)>threshold))
        for item in range(1,n+1):
            i,j=np.where(labels==item)
            if len(i)<3:
                continue
            delta_y,delta_x=raster.y[i],raster.x[j]
            returned=data[i,j]
            peak=int(np.argmax(abs(returned)))
            components.append({'kind':'higher on return' if direction==1 else 'lower on return',
                               'centroid_mm':[float(delta_x.mean()),float(delta_y.mean())],
                               'extent_mm':[[float(delta_x.min()-dx/2),float(delta_y.min()-dy/2)],
                                            [float(delta_x.max()+dx/2),float(delta_y.max()+dy/2)]],
                               'area_mm2':float(abs(dx*dy)*len(i)),
                               'peak_difference_s':float(returned[peak]),
                               'peak_xy_mm':[float(delta_x[peak]),float(delta_y[peak])],
                               'mean_local_difference_s':float(returned.mean())})
    components.sort(key=lambda item: item['area_mm2'],reverse=True)
    return components


def _weighted(quantity,weights):
    return float(np.sum(quantity*weights)/np.sum(weights))


def _noise_status(forward,retarded,tolerance):
    f=forward['whitened_RMS_per_component']
    r=retarded['whitened_RMS_per_component']
    return {
        'primary_model_on_return':f<=tolerance,
        'return_model_on_primary':r<=tolerance,
        'largest_cross_whitened_error':max(f,r),
        'classification':'both transfers consistent' if max(f,r)<=tolerance else
                         'asymmetric electrical prediction' if min(f,r)<=tolerance else
                         'both visits challenge the opposite conductivity image',
    }


def revisit(primary,secondary,band,raw=None,qualification=None):
    independent_visits(primary,secondary)
    shared_geometry(primary,secondary)
    if primary.specimen!=secondary.specimen:
        raise InputError('The return comparison requires the same physical specimen identity.')
    independent_band=matching_band(primary,band,secondary)
    options=SolveOptions.read(raw)
    need=Adoption.create(primary,qualification)
    original=nonlinear(primary,band,raw)
    returned=nonlinear(secondary,independent_band,raw)
    chamber=original.chamber
    model=ElectrodeModel(chamber)
    left=cross_forecast(model,original.conductance,secondary,independent_band,options)
    right=cross_forecast(model,returned.conductance,primary,band,options)
    accepted=_noise_status(left,right,need.cross_noise_limit)
    candidate=original.active&returned.active
    common=candidate&(original.coverage>=need.reach_minimum)&(returned.coverage>=need.reach_minimum)
    if common.sum()<6:
        raise InputError('The two visits share too little physically reached area for an independent image comparison.')
    delta=returned.conductance-original.conductance
    weights=chamber.area[common]
    excess=abs(delta.real)>need.same_sheet_limit
    too_high=common&excess
    out_of_scope=candidate&~common
    resolution=chamber.raster(options.raster_width)
    real_change,native_ok=resolution.from_cells(delta.real,common)
    beta_change,_=resolution.from_cells(delta.imag,common)
    old_sigma,_=resolution.from_cells(original.conductance.real,common)
    new_sigma,_=resolution.from_cells(returned.conductance.real,common)
    damage,all_possible=resolution.from_cells(excess,common)
    unresolved,_=resolution.from_cells(out_of_scope)
    county=_flagged_zones(resolution,delta.real,common,need.same_sheet_limit)
    exceeded=bool(too_high.any())
    result='material image change' if exceeded else 'repeatable within measured image scope'
    if not (accepted['primary_model_on_return'] and accepted['return_model_on_primary']):
        result='electrical prediction disagreement; localized agreement is conditional'
    return {
        'status':result,'specimen':primary.specimen,'datum':primary.datum,'physical_frequency':primary.bands[band].public(),
        'archives':[primary.public(),secondary.public()],'configuration':options.public(),
        'scope':{'precision_rule_s':need.same_sheet_limit,'common_relative_reach_threshold':need.reach_minimum,
                 'maximum_standardized_cross_error':need.cross_noise_limit,'survey':need.retain_region},
        'summary':{'common_image_mm2':float(weights.sum()),'possible_effective_image_mm2':float(chamber.area[candidate].sum()),
                   'below_relative_reach_mm2':float(chamber.area[out_of_scope].sum()),'available_triangles':int(common.sum()),
                   'area_weighted_conductance_difference_s':_weighted(delta.real[common],weights),
                   'root_mean_square_conductance_difference_s':float(np.sqrt(_weighted(delta[common].real**2,weights))),
                   'maximum_qualified_conductivity_difference_s':float(np.max(abs(delta.real[common]))),
                   'fraction_over_conductivity_difference_limit':float(chamber.area[too_high].sum()/weights.sum()),
                   'reconstructed_images_verified_with_own_held_sources':[original.summary['held']['status'],returned.summary['held']['status']]},
        'final_cross_electrical_status':accepted,'cross_forecasts':[left,right],
        'local_change_components':county,
        'raster':resolution.public()|{'primary_s':old_sigma.tolist(),'return_s':new_sigma.tolist(),
                                      'real_change_s':real_change.tolist(),'imaginary_change_s':beta_change.tolist(),
                                      'support':native_ok.tolist(),'exceeds_local_limit':damage.tolist(),
                                      'weak_or_missing':unresolved.tolist()},
        'pointwise_change_real_imag_s':complex_parts(delta).tolist(),'pointwise_common_support':common.tolist(),
    }
