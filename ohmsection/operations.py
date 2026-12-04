"""Bind the workbench's user operations to the original electrical observations."""

from dataclasses import dataclass

from . import VERSION
from .audit import repeat_audit, repeat_spatial_weights, reciprocal_audit, wiring_rank
from .contact import contact_fit
from .coupons import reference_coupon
from .diagnostics import adjoint_check, field_report, local_conditioning, resolution
from .difference import differential
from .electrical import Acquisition, pickup_repeatability
from .inverse import SolveOptions, nonlinear
from .impact import terminal_sweep, uncertainty_contact
from .joint_noise import noise_audit
from .metrology import line_profile, measured_area, survey_markers
from .native import stable_json
from .revisit import revisit
from .regions import conductive_regions
from .response_operator import terminal_response
from .robustness import prior_comparison, source_holdout
from .scope import scope_fit
from .spectra import solve_spectrum, trace_frequency
from .storage import source_id
from .topology import Chamber
from .timing import series_timing_archive, timing_qualification
from .units import InputError, choose, integral, mapping, real


@dataclass(frozen=True)
class Tool:
    id: str
    label: str
    explanation: str
    options: tuple
    second: str | None
    images: tuple

    def public(self):
        return {'id':self.id,'label':self.label,'instruction':self.explanation,'settings':list(self.options),
                'secondary_source_role':self.second,'available_images':list(self.images)}


TOOLS=(
    Tool('originals','Acquisition','Inspect independent ADC words, signed phasors and timing support.',
         ('band','shot','repeat','component'),None,('voltage_adc','current_adc')),
    Tool('transfer','Complex transfer','Use simultaneous current and pickup to read complex electrical transfer.',
         ('band','shot'),None,()),
    Tool('hall-handover','Fixture handover · 检具交接单','Thermoelectric-corrected transverse Hall response with lock-angle, same-field, reception-cadence and three-way receipt decisions for a hall-transfer outer package.',
         ('hall_sha256','signed_use'),None,()),
    Tool('reciprocity','Reciprocity','Compare genuinely reversed, separately recorded four-terminal connections.',
         ('band',),None,()),
    Tool('chamber','Chamber field','Solve finite electrode potentials and current density against the physical survey.',
         ('band','shot','field_component','width'),'contact reference (optional)',('potential_image','density_image')),
    Tool('contact','Contact calibration','Fit independently measured contact impedance on the certified blank sheet.',
         ('band','contact_prior'),None,()),
    Tool('reach','Spatial reach','Resolve actual excitation coverage and a point-spread response at a physical site.',
         ('band','solve','position','contrast'),None,('available_source_reach','linear_resolution_kernel')),
    Tool('differential','Change image','Recover sheet change from independently matched physical observations.',
         ('band','solve'),'independent blank or reference',('conductance_change_s','susceptance_change_s','actual_reach_relative')),
    Tool('absolute','Sheet image','Reconstruct bounded complex conductivity and forecast unseen source patterns.',
         ('band','solve','metrology'),'contact reference (optional)',('conductance_s','susceptance_s','source_reach_relative')),
    Tool('spectral','Frequency separation','Separate conductance and dispersive response, then evaluate a held physical frequency.',
         ('solve',),None,('conductance_s','susceptance_at_1khz_s')),
    Tool('return','Independent return','Compare independently rebuilt conductivity images and test cross-visit predictions.',
         ('band','solve','return_scope'),'independent second visit',('real_change_s','primary_s','return_s','imaginary_change_s')),
)
SUPPLEMENTS=(
    Tool('scope','Raw scope','Fit on the original two independent instrument clocks.',
         ('harmonics',),None,()),
    Tool('markers','Survey witness','Inspect camera-backed surveyed terminal markers.',
         ('marker_radius','marker_snr'),None,('raw_pixels',)),
    Tool('repeat-audit','Repeat stability','Compare phasor drift and independent original repeats.',
         ('band','repeat_threshold'),None,()),
    Tool('noise','Pickup noise','Inspect jointly acquired pickup correlations across supported repeats.',
         ('band','shot'),None,()),
    Tool('timing','Phase clock check','Read the measured phase authority of the separate current and voltage recorders.',
         ('band','shot','phase_bound'),None,()),
    Tool('terminal-operator','Terminal response','Recover only the boundary response supported by actual four-terminal transfers.',
         ('band','operator_kind','support_cutoff'),None,('terminal_response_raster',)),
    Tool('contact-impact','Contact uncertainty','Propagate independently measured terminal impedance uncertainty into the sheet image.',
         ('band','shot','solve','terminal','confidence'),None,('image_uncertainty','reactive_uncertainty')),
    Tool('source-check','Source exclusion','Reconstruct while withholding actually acquired physical current.',
         ('band','solve','excluded_sources','tolerance_s'),None,('conductance_change_s','susceptance_change_s')),
    Tool('prior-check','Image stability','Compare measured held forecasts and sheet images for spatial smoothing choices.',
         ('band','solve','smoothing_scales'),None,('conductance_s','susceptance_s')),
    Tool('reference-coupon','Reference coupon','Check the certified uniform sheet with genuine unused acquisitions.',
         ('band','coupon_tolerance'),None,()),
    Tool('source-rank','Source rank','Evaluate the captured zero-sum physical excitation span.',
         ('band','source_role'),None,()),
)
BY_ID={tool.id:tool for tool in TOOLS+SUPPLEMENTS}
SCOPE='return_scope'


def catalog():
    return {'core':[t.public() for t in TOOLS],'additional':[t.public() for t in SUPPLEMENTS]}


@dataclass(frozen=True)
class Request:
    tool: Tool
    primary: str
    secondary: str | None
    settings: dict

    @classmethod
    def read(cls,raw):
        document=mapping(raw,'Physical calculation request')
        if set(document)-{'operation','primary','secondary','settings','version'}:
            raise InputError('Use only known calculation request fields and explicit acquisition identities.')
        mode=choose(document.get('operation'),'Sheet operation',tuple(BY_ID))
        tool=BY_ID[mode]
        incoming=document.get('secondary')
        second=None if incoming in (None,'') else source_id(incoming)
        if tool.second is None and second is not None:
            raise InputError('This physical operation has a single source archive.')
        if tool.second is not None and '(optional)' not in tool.second and second is None:
            raise InputError(f'This operation needs its {tool.second}.')
        settings=mapping(document.get('settings',{}),'Known instrument operation settings')
        if set(settings)-set(tool.options):
            raise InputError('A setting is outside the physical operation being run.')
        if len(stable_json(settings))>11000:
            raise InputError('Settings exceed the bounded physical operation size.')
        return cls(tool,source_id(document.get('primary')),second,settings)

    @property
    def contents(self):
        return {'operation':self.tool.id,'primary':self.primary,'secondary':self.secondary,
                'settings':self.settings,'version':VERSION}


def _take_source(archive,options):
    band,_=archive.band(options.get('band'))
    shot,_=archive.shot(options.get('shot'))
    return band,shot


def _original_views(archive,options,unused):
    band,shot=_take_source(archive,options)
    component=choose(options.get('component','I'),'Native phasor component',('I','Q'))
    appear=Acquisition(archive)
    index=integral(options.get('repeat',0),'Original repeat',0,archive.repetitions-1)
    return {'sample':appear.view(band,shot,index),
            'voltage_adc':appear.native_raster(band,index,'voltage',component),
            'current_adc':appear.native_raster(band,index,'current',component),
            'coverage':appear.coverage(band),'measured_current_stability':repeat_spatial_weights(archive,band,shot)}


def _transfer_views(archive,options,unused):
    band,shot=_take_source(archive,options)
    look=Acquisition(archive)
    sampled=look.rows(band,shot)
    forecast=[row.public(archive.electrodes) for row in sampled]
    return {'source':archive.drives[shot].public(),'frequency':archive.bands[band].public(),'physical_transfer_pairs':forecast,
            'supported_pair_count':len(forecast),'frequency_trace':None if not sampled else trace_frequency(archive,shot,sampled[0].pickup),
            'pickup_repeatability':pickup_repeatability(look,band,shot),
            'coverage':look.coverage(band),'unit':'Ohms from independent millivolt and milliampere observations.'}


def _reciprocal_views(archive,options,unused):
    band,_=_take_source(archive,options)
    report=reciprocal_audit(archive,band)
    report['tracked_acquisition_support']=Acquisition(archive).coverage(band)
    return report


def _chamber_view(archive,options,reference):
    band,shot=_take_source(archive,options)
    width=integral(options.get('width',84),'Spatial raster width',30,220)
    return field_report(archive,band,shot,width,options.get('field_component','amplitude'),reference)


def _contact_view(archive,options,unused):
    band,_=_take_source(archive,options)
    return contact_fit(archive,band,options.get('contact_prior',1.))


def _reach_view(archive,options,unused):
    band,_=_take_source(archive,options)
    target=options.get('position',[0.,0.])
    if not isinstance(target,list) or len(target)!=2:
        raise InputError('Use one physical x/y pair from the conductor plane.')
    settings=options.get('solve')
    contrast=options.get('contrast','conductance')
    result=resolution(archive,band,settings,target[0],target[1],contrast)
    result['independent_numerical_adjoint_check']=adjoint_check(archive,band,settings,target)
    return result


def _difference_view(archive,options,reference):
    band,_=_take_source(archive,options)
    return differential(archive,reference,band,options.get('solve'))


def _sheet_view(archive,options,reference):
    band,_=_take_source(archive,options)
    supplied=options.get('solve')
    output=nonlinear(archive,band,supplied,reference)
    policy=SolveOptions.read(supplied)
    result=output.public(policy.raster_width)
    measure=options.get('metrology')
    if measure is None:
        return result
    measure=mapping(measure,'Physical image measurement tools')
    if set(measure)-{'region_polygon_mm','line_mm','threshold'}:
        raise InputError('Choose image metrology using actual region or line coordinates.')
    if measure.get('region_polygon_mm') is not None:
        result['physical_area_calculation']=measured_area(output.chamber,output.conductance,output.active,
                                          measure['region_polygon_mm'],output.coverage)
    if measure.get('threshold') is not None:
        result['connected_conductive_regions']=conductive_regions(output,measure['threshold'])
    if measure.get('line_mm') is not None:
        section=measure['line_mm']
        if not isinstance(section,list) or len(section)!=2:
            raise InputError('A sheet section has two actual physical endpoints.')
        result['physical_transect']=line_profile(output.chamber,output.conductance,output.active,*section)
    return result


def _spectral_view(archive,options,unused):
    return solve_spectrum(archive,options.get('solve'))


def _independent_view(archive,options,reference):
    band,_=_take_source(archive,options)
    scope=options.get(SCOPE)
    if scope is not None:
        scope=mapping(scope,'Independent return tolerance')
        if set(scope)-{'local_difference_s','min_relative_reach','cross_standard_error'}:
            raise InputError('Choose known electrical and image repeatability tolerances.')
    return revisit(archive,reference,band,options.get('solve'),scope)


def _scope_view(archive,options,unused):
    return scope_fit(archive,options.get('harmonics',3))


def _marker_view(archive,options,unused):
    return survey_markers(archive,options.get('marker_radius',3.9),options.get('marker_snr',4.5))


def _repeat_view(archive,options,unused):
    band,_=_take_source(archive,options)
    selected=options.get('repeat_threshold',.05)
    return repeat_audit(archive,band,false_discovery=selected)


def _noise_view(archive,options,unused):
    band,shot=_take_source(archive,options)
    observed=Acquisition(archive).batch(band,correlated=True)
    return noise_audit(observed,archive.drives[shot].id)


def _timing_view(archive,options,unused):
    band,shot=_take_source(archive,options)
    result=timing_qualification(archive,band,shot,options.get('phase_bound',2.5))
    pairs=result['physical_pairs']
    if pairs:
        first=pairs[0]['pickup_index']
        result['same_pickup_independent_bands']=series_timing_archive(archive,shot,first)
    return result


def _response_view(archive,options,unused):
    band,_=_take_source(archive,options)
    return terminal_response(archive,band,options.get('operator_kind','reciprocal'),
                             support=options.get('support_cutoff',.985))


def _contact_impact_view(archive,options,unused):
    band,shot=_take_source(archive,options)
    result=uncertainty_contact(archive,band,options.get('solve'),options.get('confidence',.95))
    result['independent_numerical_contact_check']=terminal_sweep(archive,band,shot,options.get('terminal',0))
    return result


def _source_check_view(archive,options,unused):
    band,_=_take_source(archive,options)
    proposed=options.get('excluded_sources',[next((item.id for item in archive.drives if item.use=='training'),None)])
    return source_holdout(archive,band,options.get('solve'),
                         {'excluded_sources':proposed,'image_tolerance_s':options.get('tolerance_s',.16)})


def _prior_check_view(archive,options,unused):
    band,_=_take_source(archive,options)
    return prior_comparison(archive,band,options.get('solve'),options.get('smoothing_scales',[.11,.22,.51]))


def _coupon_view(archive,options,unused):
    band,_=_take_source(archive,options)
    return reference_coupon(archive,band,options.get('coupon_tolerance',.018))


def _rank_view(archive,options,unused):
    band,_=_take_source(archive,options)
    return wiring_rank(archive,band,options.get('source_role'))


DISPATCH={
    'originals':_original_views,
    'transfer':_transfer_views,
    'reciprocity':_reciprocal_views,
    'chamber':_chamber_view,
    'contact':_contact_view,
    'reach':_reach_view,
    'differential':_difference_view,
    'absolute':_sheet_view,
    'spectral':_spectral_view,
    'return':_independent_view,
    'scope':_scope_view,
    'markers':_marker_view,
    'repeat-audit':_repeat_view,
    'source-rank':_rank_view,
    'noise':_noise_view,
    'timing':_timing_view,
    'terminal-operator':_response_view,
    'contact-impact':_contact_impact_view,
    'source-check':_source_check_view,
    'prior-check':_prior_check_view,
    'reference-coupon':_coupon_view,
}


def run(repository,raw):
    request=Request.read(raw)
    primary=repository.archive(request.primary)
    secondary=None if request.secondary is None else repository.archive(request.secondary)
    if request.tool.id=='hall-handover':
        from .hall_handover import evaluate_bytes
        hall_sha=request.settings.get('hall_sha256')
        if not isinstance(hall_sha,str) or not hall_sha:
            raise InputError('Choose a retained hall-transfer package for the handover sheet.')
        filename,package_raw=repository.hall_package(hall_sha)
        computed=evaluate_bytes(package_raw,filename,request.settings.get('signed_use') or None)
    else:
        computed=DISPATCH[request.tool.id](primary,request.settings,secondary)
    computed['method_id']=request.tool.id
    computed['method_label']=request.tool.label
    hall_evidence=None
    if request.tool.id=='hall-handover':
        inner={}
        for mount,session in computed.get('sessions',{}).items():
            for polarity,info in session.get('inner_archives',{}).items():
                inner[f'{mount}/{polarity}.zip']={'archive_id':info['archive_id'],'sha256':info['sha256']}
        hall_evidence={'sha256':request.settings.get('hall_sha256'),
                       'signed_use':request.settings.get('signed_use') or 'auto',
                       'inner_archives':inner,
                       'selected_issuance':computed.get('selected_issuance'),
                       'receipt_verdict':computed.get('receipt_verdict',{}).get('verdict')}
    computed['original_evidence']={
        'primary':{'archive_id':primary.id,'sha256':primary.sha256,'geometry_sha256':primary.geometry_hash,
                   'native_visit':primary.visit,'provenance':primary.kind},
        'secondary':None if secondary is None else {'archive_id':secondary.id,'sha256':secondary.sha256,
                    'geometry_sha256':secondary.geometry_hash,'native_visit':secondary.visit,'provenance':secondary.kind},
        'hall_package':hall_evidence}
    if request.tool.id in ('absolute','differential','spectral','return','reach','source-check','prior-check','contact-impact'):
        computed['survey_overlay']=survey_overlay(primary)
    return repository.calculated(request.contents,computed)


def survey_overlay(native):
    chamber=Chamber.from_archive(native)
    return {'extent_mm':chamber.extent.tolist(),'boundary_segments_mm':chamber.boundary.tolist(),
            'terminal_marks':[{'name':name,'center_mm':xy.tolist(),'contact_length_mm':float(length)}
                              for name,xy,length in zip(native.electrodes,chamber.terminal_center,chamber.terminal_length)]}


def archive_description(native):
    chamber=Chamber.from_archive(native)
    report=native.public()
    report['certified_calibration_usable']=native.manifest.get('sheet_role')=='certified_contact_calibration'
    report['native_source_roles']={name:sum(entry.use==name for entry in native.drives) for name in ('training','held','audit')}
    report['archive_has_survey_camera']='marker_adc' in native.arrays
    report['mesh_physical_area_mm2']=float(chamber.area.sum())
    report['source_download_path']=f'/api/originals/{native.id}/download'
    report['survey_overlay']=survey_overlay(native)
    return report
