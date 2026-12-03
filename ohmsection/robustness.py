"""Physical predictive checks on source exclusions and image model robustness."""

from dataclasses import dataclass

import numpy as np

from .contact import read_source
from .electrical import Acquisition, TransferBatch
from .fem import ElectrodeModel
from .inverse import SolveOptions, nonlinear
from .units import InputError, integral, mapping, real


@dataclass(frozen=True)
class Withholding:
    excluded: tuple
    available: tuple
    minimum_rows: int
    max_error: float

    @classmethod
    def read(cls,archive,raw,options):
        settings=mapping(raw,'True known source exclusions')
        offered=settings.get('excluded_sources')
        if not isinstance(offered,list) or not 1<=len(offered)<=4 or any(not isinstance(i,str) for i in offered):
            raise InputError('Choose one through four actually recorded training sources to withhold.')
        available=list(options.only_sources or [item.id for item in archive.drives if item.use=='training'])
        excluded=tuple(dict.fromkeys(offered))
        if any(one not in available for one in excluded):
            raise InputError('An excluded source must have belonged to the physical training configuration.')
        active=tuple(item for item in available if item not in excluded)
        if len(active)<3:
            raise InputError('Keep at least three sources for inverse fitting when withholding a physical current.')
        return cls(excluded,active,
                   integral(settings.get('minimum_excluded_rows',6),'Required actual withheld pickup rows',2,300),
                   real(settings.get('threshold_standard_error',4.5),'Source exclusion forecast error limit',1.,30.))


def _predict(transfer,matrix,gamma,contact):
    field=matrix.create(gamma,contact)
    actual=field.observations(transfer.currents,transfer.pairs)
    return transfer.diagnostics(actual)


def _global_image_statistics(chamber,baseline,rival,region,multiplier):
    r=region&baseline.active&rival.active
    area=chamber.area[r]
    values=rival.conductance[r]-baseline.conductance[r]
    where=np.flatnonzero(r)
    index=int(np.argmax(np.abs(values.real)))
    greatest=where[index]
    strong=abs(values.real)>multiplier
    a={'jointly_supported_area_mm2':float(area.sum()),
       'conductivity_difference_RMS_s':float(np.sqrt(np.average(values.real**2,weights=area))),
       'susceptance_difference_RMS_s':float(np.sqrt(np.average(values.imag**2,weights=area))),
       'largest_conductivity_change_s':float(values.real[index]),
       'largest_conductivity_change_mm':chamber.centers[greatest].tolist(),
       'change_above_requested_area_mm2':float(area[strong].sum()),
       'physical_material_change_limit_s':multiplier}
    actual=rival.conductance-baseline.conductance
    return a,actual,r


def _extent_change(chamber,delta,available,width):
    raster=chamber.raster(width)
    real,support=raster.from_cells(delta.real,available)
    imag,_=raster.from_cells(delta.imag,available)
    return raster.public()|{'conductance_change_s':real.tolist(),'susceptance_change_s':imag.tolist(),'support':support.tolist()}


def _out_of_fit_groups(acq,band,repeated,rule):
    live=acq.group(band,role={'training'},minimum=repeated,sources=rule.excluded)
    if len(live)<rule.minimum_rows:
        raise InputError('Native masks leave too few actual observed pickups on the withheld source group.')
    seen=set(item.source for item in live)
    missing=set(rule.excluded)-seen
    if missing:
        raise InputError('At least one withheld original lacks any usable independent voltage pickup.')
    return live


def source_holdout(archive,band,raw,check):
    options=SolveOptions.read(raw)
    rules=Withholding.read(archive,check,options)
    tolerance=real(check.get('image_tolerance_s',.16),'Material-image withholding tolerance in S per square',.001,10.)
    first=options.public()
    first['training_sources']=list(first['training_sources']) if first['training_sources'] else None
    masked=first|{'training_sources':list(rules.available)}
    holder=Acquisition(archive)
    held=_out_of_fit_groups(holder,band,options.minimum_repeats,rules)
    excluded=TransferBatch.create(held,options.correlated)
    baseline=nonlinear(archive,band,first)
    fitted=nonlinear(archive,band,masked)
    chamber=baseline.chamber
    z=read_source(archive,band).checked()
    field=ElectrodeModel(chamber)
    upper=_predict(excluded,field,baseline.conductance,z)
    unseen=_predict(excluded,field,fitted.conductance,z)
    requirement=unseen['whitened_RMS_per_component']<=rules.max_error
    provision,variation,support=_global_image_statistics(chamber,baseline,fitted,np.ones(chamber.size,bool),tolerance)
    return {'status':'held original sources agree' if requirement else 'held original sources exceed error limit',
            'source_selection':{'held_out_source_ids':list(rules.excluded),'source_ids_kept_for_fitting':list(rules.available),
                                'actual_frequency':archive.bands[band].public(),'held_forecast_std_cutoff':rules.max_error,
                                'measured_unseen_pickup_count':len(held)},
            'reference_fitted_to_all_training':upper,'experiment_predicted_with_excluded_measured_sources':unseen,
            'independent_designated_holdout':fitted.summary['held'],
            'support_and_image_change':provision,'raster':_extent_change(chamber,variation,support,options.raster_width),
            'validation_rule':'Exclusion applies to source patterns and their ADC picks, including every measured repetition. '
                              'The forecast uses those physically recorded current inputs only after reconstruction.'}


def _alternatives(archive,band,settings,values):
    modes=[]
    for new in values:
        option=dict(settings,prior_strength=new)
        reconstruction=nonlinear(archive,band,option)
        modes.append((new,reconstruction))
    return modes


def prior_comparison(archive,band,raw,scales):
    settings=SolveOptions.read(raw).public()
    if settings['training_sources'] is not None:
        settings['training_sources']=list(settings['training_sources'])
    if not isinstance(scales,list) or not 2<=len(scales)<=5:
        raise InputError('Compare two through five regularization choices on common physical data.')
    magnitudes=[real(item,'Compared spatial prior strength',.002,12.) for item in scales]
    if len(set(magnitudes))!=len(magnitudes):
        raise InputError('Spatial prior choices need separate physical values.')
    records=_alternatives(archive,band,settings,magnitudes)
    best_index=min(range(len(magnitudes)),key=lambda i: records[i][1].summary['held'].get('complex_RMS_ohms',np.inf))
    best=records[best_index][1]
    details=[]
    chamber=best.chamber
    all_cells=np.ones(chamber.size,bool)
    for weight,recipe in records:
        shift,_,_= _global_image_statistics(chamber,best,recipe,all_cells,.16)
        metrics=recipe.summary
        details.append({'prior_strength':weight,'training_RMS_ohms':metrics['training']['complex_RMS_ohms'],
                        'physical_held_RMS_ohms':metrics['held'].get('complex_RMS_ohms'),
                        'held_qualification':metrics['held']['status'],
                        'image_difference_vs_smallest_held_residual':shift})
    return {'analysis':'Common data and a comparison of physically observed holdout scores across image smoothing.',
            'tested_settings':details,'lowest_held_residual_prior':magnitudes[best_index],
            'raster':best.raster(settings['raster_width']),'effective_frequency_hz':archive.bands[band].physical_hz,
            'scope':'The held pattern minimum is an exploratory comparison of these chosen fits. It is no longer a blind final result.'}
