"""Measured conductivity regions on the actual surveyed mesh, with retained boundaries."""

from collections import defaultdict
from dataclasses import dataclass

import numpy as np
from scipy.sparse.csgraph import connected_components

from .units import InputError, choose, integral, mapping, real


@dataclass(frozen=True)
class Threshold:
    sign: str
    target: str
    cutoff: float
    meaningful_area: float
    reach_cutoff: float
    max_regions: int

    @classmethod
    def read(cls,raw):
        value=mapping(raw,'Physical image threshold settings')
        if set(value)-{'comparison','quantity','threshold_s','minimum_area_mm2','minimum_reach','maximum_regions'}:
            raise InputError('Use established conductance or susceptance image threshold settings.')
        return cls(choose(value.get('comparison','above'),'Physical threshold comparison',('above','below')),
                   choose(value.get('quantity','conductance'),'Electrical image scalar',('conductance','susceptance')),
                   real(value.get('threshold_s',.9),'Sheet threshold in S per square',-10000.,10000.),
                   real(value.get('minimum_area_mm2',14.),'Minimum connected surveyed region area',.01,1e10),
                   real(value.get('minimum_reach',.15),'Minimum relative actual electrical reach',0.,20.),
                   integral(value.get('maximum_regions',12),'Maximum reported region count',1,72))

    def select(self,values):
        component=values.real if self.target=='conductance' else values.imag
        sign=(component>=self.cutoff) if self.sign=='above' else (component<=self.cutoff)
        return component,sign

    def public(self):
        return {'comparison':self.sign,'quantity':self.target,'threshold_s':self.cutoff,
                'minimum_area_mm2':self.meaningful_area,'minimum_reach':self.reach_cutoff,'maximum_regions':self.max_regions}


def _second_moment(positions,areas,mean):
    local=positions-mean
    single=np.einsum('tik,til->tkl',local,local)
    sums=local.sum(axis=1)
    both=np.einsum('ti,tj->tij',sums,sums)
    physical=np.einsum('t,tkl->kl',areas,(single+both)/12)/areas.sum()
    return physical


def _frontier(chamber,component):
    endpoints=defaultdict(int)
    for triangle in chamber.cells[component]:
        for a,b in zip(triangle,np.roll(triangle,-1)):
            edge=(int(min(a,b)),int(max(a,b)))
            endpoints[edge]+=1
    outside=np.asarray([pair for pair,count in endpoints.items() if count==1],dtype=int)
    if not len(outside):
        raise InputError('The selected physical connected region has no measured frontier.')
    border=chamber.vertices[outside]
    edge_on_wall={tuple(one) for one in chamber.coast}
    is_outer=np.asarray([pair in edge_on_wall for pair in map(tuple,outside)])
    length=np.linalg.norm(border[:,1]-border[:,0],axis=-1)
    return border,length,is_outer


def _summarize(chamber,region,image,destination,candidate,reach):
    entries=chamber.cells[region]
    points=chamber.vertices[entries]
    area=chamber.area[region]
    center=np.average(chamber.centers[region],weights=area,axis=0)
    measure=_second_moment(points,area,center)
    singular,axis=np.linalg.eigh(measure)
    ax=axis[:,1]
    if ax[0]<0:
        ax=-ax
    edges,perimeter,walls=_frontier(chamber,region)
    shape=points.reshape(-1,2)
    all_area=float(area.sum())
    normalized=float(np.sqrt(max(singular[0],1e-18)/max(singular[1],1e-18)))
    smooth=4*np.pi*all_area/max(float(perimeter.sum())**2,1e-18)
    records={'region_area_mm2':all_area,'centroid_mm':center.tolist(),'mean_value_s':float(np.average(image[region],weights=area)),
             'conductivity_image_range_s':[float(image[region].min()),float(image[region].max())],
             'equivalent_circle_diameter_mm':float(2*np.sqrt(all_area/np.pi)),
             'planar_region_principal_direction':ax.tolist(),'geometry_aspect_minor_major':normalized,
             'principal_standard_lengths_mm':np.sqrt(np.maximum(singular,0)).tolist(),
             'measured_extent_mm':[shape.min(axis=0).tolist(),shape.max(axis=0).tolist()],
             'mesh_exact_perimeter_mm':float(perimeter.sum()),'fraction_of_boundary_on_conductor_wall':float(perimeter[walls].sum()/perimeter.sum()),
             'normalized_compactness':smooth,'frontier_segments_mm':edges.tolist(),
             'minimum_active_reach':float(reach[region].min()),'mean_active_reach':float(np.average(reach[region],weights=area)),
             'triangle_count':len(region)}
    opposing=chamber.neighbors[region].nonzero()[1]
    nearby=opposing[~candidate[opposing]|~destination[opposing]]
    if len(nearby):
        records['touches_finite_observation_mask_edge']=True
        records['outside_support_neighbor_cells']=np.unique(nearby).tolist()
    else:
        records['touches_finite_observation_mask_edge']=False
    return records


def conductive_regions(result,raw):
    spec=Threshold.read(raw)
    chamber=result.chamber
    intensity,pick=spec.select(result.conductance)
    accepted=result.active&(result.coverage>=spec.reach_cutoff)
    selected=accepted&pick
    missing=result.active&~accepted&pick
    included=np.flatnonzero(selected)
    if not len(included):
        return {'settings':spec.public(),'status':'no supported image region qualifies','regions':[],
                'area_unresolved_mm2':float(chamber.area[missing].sum())}
    count,labels=connected_components(chamber.neighbors[included][:,included],directed=False)
    active=[]
    rejected=0.
    considered=[]
    for i in range(count):
        part=included[labels==i]
        area=float(chamber.area[part].sum())
        if area<spec.meaningful_area:
            rejected+=area
            continue
        considered.append((area,part))
    assignment=np.zeros(chamber.size,int)
    considered.sort(key=lambda p:p[0],reverse=True)
    for choice,(area,region) in enumerate(considered[:spec.max_regions],1):
        assigned=_summarize(chamber,region,intensity,accepted,result.active,result.coverage)
        assigned['region_index']=choice
        active.append(assigned)
        assignment[region]=choice
    target=chamber.raster(84)
    colors,supported=target.from_cells(assignment,accepted)
    return {'settings':spec.public(),'status':'regions measured' if active else 'all measured components below physical area limit',
            'regions':active,'distinct_supported_region_count':len(active),
            'threshold_area_mm2':float(chamber.area[included].sum()),
            'area_below_minimum_region_size_mm2':rejected,
            'area_lost_by_report_limit_mm2':sum(area for area,_ in considered[spec.max_regions:]),
            'area_unresolved_mm2':float(chamber.area[missing].sum()),
            'assigned_spatial_regions':target.public()|{'image':colors.tolist(),'support':supported.tolist(),
                           'unit':'Connected physical region index; zero is supported sheet below threshold.'},
            'scope':'A region is one connected set of supported mesh cells sharing physical edges.'}
