"""Physical area, transects and surveyed camera marker inspection."""

from dataclasses import dataclass
import math

import numpy as np

from .fem import complex_parts
from .topology import Chamber
from .units import InputError, integral, mapping, real, rows


def _point_pair(coord,label):
    return np.asarray([real(item,label,-1e5,1e5) for item in rows(coord,label,2,2)])


def _cross(a,b):
    return a[...,0]*b[...,1]-a[...,1]*b[...,0]


def _source_xy(raw,label,minimum,maximum):
    return np.stack([_point_pair(item,label) for item in rows(raw,label,minimum,maximum)])


def _shoelace(region):
    return float(_cross(region,np.roll(region,-1,axis=0)).sum()/2)


def _bend(origin,a,b):
    return _cross(a-origin,b-origin)


def _inside_polygon(points,polygon):
    point=np.asarray(points)
    status=np.zeros(len(point),bool)
    for a,b in zip(polygon,np.roll(polygon,-1,axis=0)):
        item=(a[1]>point[:,1])!=(b[1]>point[:,1])
        well=np.zeros(len(point),bool)
        if item.any():
            level=point[item,1]
            boundary=(b[0]-a[0])*(level-a[1])/(b[1]-a[1])+a[0]
            well[item]=point[item,0]<boundary
        status ^= well
    return status


def _convex_polygon(raw):
    value=_source_xy(raw,'Physical image polygon vertex',3,24)
    if len(np.unique(value,axis=0))<len(value):
        raise InputError('The image region needs distinct boundary vertices in order.')
    absolute_scale=max(float(np.ptp(value,axis=0)@np.ptp(value,axis=0)),1e-9)
    turns=_bend(value,np.roll(value,-1,axis=0),np.roll(value,-2,axis=0))
    area=_shoelace(value)
    slack=absolute_scale*1e-12
    if abs(area)<slack or (not (turns>slack).all() and not (turns<-slack).all()):
        raise InputError('Measure a strictly convex physical region in ordered boundary coordinates.')
    if area<0:
        value=value[::-1]
    for a,b in zip(value,np.roll(value,-1,axis=0)):
        sides=_bend(a,b,value)
        if (sides<-slack).any():
            raise InputError('The measurement region edges cannot cross each other.')
    return value


def _clip_edge(subject,a,b):
    if not len(subject):
        return subject
    result=[]
    e=b-a
    x=subject[-1]
    d=_cross(e,x-a)
    for y in subject:
        s=_cross(e,y-a)
        if d*s<0:
            result.append(x+(y-x)*(d/(d-s)))
        if s>=0:
            result.append(y)
        x,d=y,s
    return np.asarray(result).reshape(-1,2)


def _intersection_area(triangle,polygon):
    present=triangle
    for a,b in zip(polygon,np.roll(polygon,-1,axis=0)):
        present=_clip_edge(present,a,b)
        if len(present)<3:
            return 0.
    return abs(_shoelace(present))


def actual_polygon_weights(chamber,polygon):
    mesh=chamber.vertices[chamber.cells]
    floor=polygon.min(axis=0)
    ceil=polygon.max(axis=0)
    box=(mesh.max(axis=1)>=floor).all(axis=1)&(mesh.min(axis=1)<=ceil).all(axis=1)
    area=np.zeros(chamber.size)
    for i in np.flatnonzero(box):
        area[i]=_intersection_area(mesh[i],polygon)
    return area


def _weighted_quantile(values,weights,levels):
    order=np.argsort(values)
    numbers=values[order]
    area=weights[order]
    cumulative=(np.cumsum(area)-area*.5)/area.sum()
    return np.interp(levels,cumulative,numbers).tolist()


def _measure_distribution(specimen,weights):
    net=weights.sum()
    avg=float(np.sum(specimen*weights)/net)
    spread=float(np.sqrt(np.sum(weights*(specimen-avg)**2)/net))
    return {'weighted_average_s':avg,'area_standard_deviation_s':spread,
            'interpolated_area_quantiles_s':_weighted_quantile(specimen,weights,[.05,.25,.5,.75,.95]),
            'absolute_range_s':[float(specimen.min()),float(specimen.max())],
            'area_integral_s_mm2':float(np.dot(specimen,weights))}


def measured_area(chamber,values,support,raw_polygon,reach=None):
    polygon=_convex_polygon(raw_polygon)
    region_area=abs(_shoelace(polygon))
    weights=actual_polygon_weights(chamber,polygon)
    touched=weights>max(1e-10,region_area*1e-13)
    ready=touched&support
    surveyed_area=float(weights.sum())
    valid_area=float(weights[ready].sum())
    base={'outline_mm':polygon.tolist(),'geometric_polygon_area_mm2':region_area,'overlapping_chamber_area_mm2':surveyed_area,
          'actual_supported_area_mm2':valid_area,'fraction_of_requested_area_supported':min(valid_area/region_area,1.),
          'intersected_mesh_cells':int(touched.sum()),'supported_mesh_cells':int(ready.sum()),
          'cell_fractions_are_exact':True}
    if not ready.any():
        return base|{'status':'polygon has no supported sheet measurement'}
    chosen=values[ready]
    area=weights[ready]
    centroids=chamber.centers[ready]
    result={'status':'supported' if valid_area>=region_area*.997 else 'partially supported',
            'mean_physical_cell_centers_mm':np.average(centroids,weights=area,axis=0).tolist(),
            'conductance':_measure_distribution(chosen.real,area),'susceptance':_measure_distribution(chosen.imag,area)}
    if reach is not None:
        selected=np.asarray(reach)[ready]
        result['weighted_relative_source_reach']=float(np.average(selected,weights=area))
        result['low_reach_area_mm2']=float(area[selected<.15].sum())
    return base|result


@dataclass(frozen=True)
class TerminalPixelFrame:
    extent: np.ndarray
    sign: int
    adc: np.ndarray
    support: np.ndarray
    expected: np.ndarray

    @classmethod
    def read(cls,archive):
        if 'marker_adc' not in archive.arrays:
            raise InputError('This electrical archive does not carry the independent survey camera sample.')
        config=mapping(archive.manifest.get('survey_preview_mm'),'Actual retained camera calibration')
        physical=_source_xy(config.get('extent_mm'),'Survey camera physical frame corners',2,2)
        if (physical[0]>=physical[1]).any():
            raise InputError('The native camera frame corners need a positive physical extent.')
        row=config.get('first_row')
        if row not in ('minimum y','maximum y'):
            raise InputError('The native marker raster needs a signed row-to-survey orientation.')
        return cls(physical,1 if row=='minimum y' else -1,archive.arrays['marker_adc'],
                   archive.arrays['marker_support'],archive.arrays['marker_location_mm'])

    @property
    def axes(self):
        lower,upper=self.extent
        h,w=self.adc.shape
        steps=(upper-lower)/[w-1,h-1]
        x=lower[0]+steps[0]*np.arange(w)
        y=lower[1]+steps[1]*np.arange(h)
        return x,y[::self.sign]


def _native_peak(markers,witness,radius,expected,minimum_snr):
    axis_x,axis_y=markers.axes
    xs=np.where(abs(axis_x-expected[0])<=radius)[0]
    ys=np.where(abs(axis_y-expected[1])<=radius)[0]
    if len(xs)<3 or len(ys)<3:
        return {'status':'aperture lies off independent survey image'}
    x,y=np.meshgrid(axis_x[xs],axis_y[ys])
    distance=(x-expected[0])**2+(y-expected[1])**2
    raw=markers.adc[np.ix_(ys,xs)].astype(float)
    valid=markers.support[np.ix_(ys,xs)]&(distance<=radius**2)
    ring=valid&(distance>(radius*.67)**2)
    if valid.sum()<12 or ring.sum()<6:
        return {'status':'insufficient independent marker and local background support'}
    baseline=float(np.median(raw[ring]))
    sigma=max(1.,1.4826*float(np.median(abs(raw[ring]-baseline))))
    core=valid&(raw>baseline+minimum_snr*sigma)
    if core.sum()<3:
        return {'status':'no measured marker at the requested signal-to-noise level','camera_noise_adc':sigma}
    net=raw[core]-baseline
    center=np.asarray([np.average(x[core],weights=net),np.average(y[core],weights=net)])
    variance_x=np.average((x[core]-center[0])**2,weights=net)
    variance_y=np.average((y[core]-center[1])**2,weights=net)
    return {'status':'independent marker found','camera_xy_mm':center.tolist(),'camera_vs_independent_survey_mm':(center-expected).tolist(),
            'camera_vs_mesh_center_mm':(center-witness).tolist(),'camera_to_mesh_distance_mm':float(np.linalg.norm(center-witness)),
            'camera_marker_width_mm':float(np.sqrt(variance_x+variance_y)),'supported_marker_pixels':int(core.sum()),
            'camera_peak_snr':float(np.max(net)/sigma),'camera_noise_adc':sigma}


def survey_markers(archive,radius=3.9,minimum_snr=4.5):
    aperture=real(radius,'Physical camera aperture radius in mm',.15,25.)
    snr=real(minimum_snr,'Measured camera marker signal-to-noise threshold',2.,30.)
    frame=TerminalPixelFrame.read(archive)
    chamber=Chamber.from_archive(archive)
    measured=[]
    for label,xy,expected,length in zip(archive.electrodes,chamber.terminal_center,frame.expected,chamber.terminal_length):
        located=_native_peak(frame,xy,aperture,expected,snr)
        measured.append({'electrode':label,'native_survey_mm':expected.tolist(),'mesh_center_mm':xy.tolist(),
                         'mesh_electrode_length_mm':float(length)}|located)
    returned=[item['camera_to_mesh_distance_mm'] for item in measured if 'camera_to_mesh_distance_mm' in item]
    return {'archive_id':archive.id,'geometry_sha256':archive.geometry_hash,'datum':archive.datum,
            'max_marker_search_mm':aperture,'minimum_marker_snr':snr,'estimated_camera_marker_count':len(returned),
            'rms_camera_to_mesh_mm':None if not returned else float(np.sqrt(np.mean(np.square(returned)))),
            'markers':measured,'raw_pixels':{'image':frame.adc.tolist(),'support':frame.support.tolist(),
                                             'x_mm':frame.axes[0].tolist(),'y_mm':frame.axes[1].tolist(),
                                             'units':'native camera ADC'},
            'observation_basis':'Markers are independently recorded survey witnesses. They do not change the finite-contact model.'}


def _ray_triangle(start,delta,triangle):
    lo,hi=0.,1.
    for a,b in zip(triangle,np.roll(triangle,-1,axis=0)):
        d0=_bend(a,b,start)
        difference=_cross(b-a,delta)
        if abs(difference)<1e-16:
            if d0<-1e-10:
                return None
            continue
        edge=-float(d0/difference)
        if difference>0:
            lo=max(lo,edge)
        else:
            hi=min(hi,edge)
        if nextafter_margin(lo)>hi:
            return None
    return lo,hi


def nextafter_margin(value):
    return value+1e-12


def line_profile(chamber,values,active,first,last):
    begin=_point_pair(first,'Physical start of the section')
    end=_point_pair(last,'Physical end of the section')
    change=end-begin
    length=float(np.linalg.norm(change))
    if not .03<=length<=150_000.:
        raise InputError('Choose two distinguishable endpoints for a physical sheet section.')
    crosses=[]
    for i,triangle in enumerate(chamber.vertices[chamber.cells]):
        cut=_ray_triangle(begin,change,triangle)
        if cut is not None:
            crosses.append((i,*cut))
    endpoints=np.unique([0.,1.]+[coordinate for _,a,b in crosses for coordinate in (a,b)])
    sections=[]
    for a,b in zip(endpoints[:-1],endpoints[1:]):
        if b-a<=1e-10:
            continue
        middle=(a+b)*.5
        sources=[i for i,lo,hi in crosses if lo<=middle<=hi]
        if not sources:
            code='outside mesh'
            value=None
        elif not all(active[i] for i in sources):
            code='unsupported cells'
            value=None
        else:
            code='supported' if len(sources)==1 else 'shared cell edge average'
            value=complex_parts(np.mean(values[sources])).tolist()
        sections.append({'from_mm':float(a*length),'through_mm':float(b*length),'physical_start_mm':(begin+a*change).tolist(),
                         'physical_end_mm':(begin+b*change).tolist(),'physical_cell_indices':sources,
                         'status':code,'admittance_s':value})
    exact=sum(row['through_mm']-row['from_mm'] for row in sections if row['admittance_s'] is not None)
    return {'length_mm':length,'supported_section_length_mm':exact,'supported_fraction':exact/length,'segments':sections}
