"""Planar survey acceptance and finite contact geometry health."""

from collections import defaultdict
from dataclasses import dataclass

import numpy as np

from .units import InputError


def cross(first,second):
    return first[...,0]*second[...,1]-first[...,1]*second[...,0]


def turn(a,b,target):
    return cross(b-a,target-a)


def polygon_area(points):
    return float(np.sum(cross(points,np.roll(points,-1,axis=0)))/2)


def _end_to_end(vertices,edges):
    lower=np.min(vertices[edges],axis=1)
    upper=np.max(vertices[edges],axis=1)
    order=np.argsort(lower[:,0],kind='stable')
    running=[]
    tol=max(float(np.max(np.ptp(vertices,axis=0)))*1e-10,1e-11)
    for index in order:
        running=[one for one in running if upper[one,0]>=lower[index,0]-tol]
        candidates=[one for one in running if upper[one,1]>=lower[index,1]-tol and lower[one,1]<=upper[index,1]+tol]
        if candidates:
            candidates=np.asarray(candidates)
            before=edges[candidates]
            presented=edges[index]
            independent=(before[:,:,None]!=presented[None,None,:]).all(axis=(1,2))
            other=before[independent]
            if len(other):
                p,q=vertices[presented]
                a,b=vertices[other].transpose(1,0,2)
                r=turn(p,q,a)
                s=turn(p,q,b)
                t=turn(a,b,p)
                u=turn(a,b,q)
                xy_tolerance=tol*max(np.linalg.norm(q-p),np.linalg.norm(b-a,axis=1).max(),1.)
                proper=((r>xy_tolerance)&(s<-xy_tolerance)|(r<-xy_tolerance)&(s>xy_tolerance))
                proper&=((t>xy_tolerance)&(u<-xy_tolerance)|(t<-xy_tolerance)&(u>xy_tolerance))
                if proper.any():
                    raise InputError('Two independently declared survey edges cross inside the sheet, invalidating the physical cells.')
                point_touch=(_has_point(a,b,p,t,xy_tolerance,tol)|_has_point(a,b,q,u,xy_tolerance,tol)|
                             _has_point(p,q,a,r,xy_tolerance,tol)|_has_point(p,q,b,s,xy_tolerance,tol))
                if point_touch.any():
                    raise InputError('Nonadjacent survey edges touch or overlap without a common measured vertex.')
        running.append(index)


def _has_point(a,b,p,orientation,collinear_tol,cartesian_tol):
    inside=(p>=np.minimum(a,b)-cartesian_tol).all(axis=-1)&(p<=np.maximum(a,b)+cartesian_tol).all(axis=-1)
    return (np.abs(orientation)<=collinear_tol)&inside


def _directed_edges(cells):
    oriented=defaultdict(list)
    for cell in cells:
        for a,b in zip(cell,np.roll(cell,-1)):
            oriented[tuple(sorted((int(a),int(b))))].append((int(a),int(b)))
    return oriented


def _loops(oriented):
    coast=[sides[0] for sides in oriented.values() if len(sides)==1]
    outgoing=defaultdict(list)
    incoming=defaultdict(list)
    for a,b in coast:
        outgoing[a].append(b)
        incoming[b].append(a)
    vertices=set(outgoing)|set(incoming)
    if not coast or any(len(outgoing[i])!=1 or len(incoming[i])!=1 for i in vertices):
        raise InputError('Each actual surveyed boundary vertex must join a unique outgoing and incoming boundary edge.')
    loops=[]
    touched=set()
    for a,_ in coast:
        if a in touched:
            continue
        start=a
        loop=[]
        while a not in touched:
            touched.add(a)
            loop.append(a)
            a=outgoing[a][0]
        if a!=start or len(loop)<3:
            raise InputError('The finite-element sheet boundary must form complete nonpinched physical loops.')
        loops.append(np.asarray(loop,int))
    return loops


@dataclass(frozen=True)
class SurveyQuality:
    loops: tuple
    signed_areas: np.ndarray
    aspect: np.ndarray
    triangle_minimum_angle: np.ndarray
    mesh_euler: int
    independent_edges: int

    def public(self,chamber):
        area=chamber.area
        return {
            'geometric_euler_characteristic':self.mesh_euler,
            'sheet_area_mm2':float(sum(area)),'geometric_edge_count':self.independent_edges,
            'outer_boundary_count':int((self.signed_areas>0).sum()),
            'internal_opening_count':int((self.signed_areas<0).sum()),
            'area_closure_error_mm2':float(abs(area.sum()-self.signed_areas.sum())),
            'edges_by_boundary':[{
                'basis':'outside' if signed>0 else 'isolated inner hole','signed_area_mm2':float(signed),
                'survey_vertices_count':len(loop),'survey_polygon_coordinates_mm':chamber.vertices[loop].tolist(),
                'perimeter_mm':float(np.linalg.norm(chamber.vertices[loop]-chamber.vertices[np.roll(loop,-1)],axis=1).sum())
            } for loop,signed in zip(self.loops,self.signed_areas)],
            'min_triangle_angle_deg':float(self.triangle_minimum_angle.min()),
            'median_min_triangle_angle_deg':float(np.median(self.triangle_minimum_angle)),
            'max_finest_triangle_aspect':float(self.aspect.max()),
            'poor_triangle_count_below_8deg':int((self.triangle_minimum_angle<8.).sum()),
            'electrode_total_perimeter_fraction':float(chamber.terminal_length.sum()/
                                      np.linalg.norm(chamber.boundary[:,0]-chamber.boundary[:,1],axis=1).sum()),
            'minimum_maximum_cell_area_mm2':[float(area.min()),float(area.max())],
        }


def quality_geometry(vertices,cells,area):
    directed=_directed_edges(cells)
    inverted=any(len(sides)==2 and sides[0]==sides[1] for sides in directed.values())
    if inverted:
        raise InputError('Two physical triangles occupy the same side of their shared survey edge.')
    edges=np.asarray(list(directed))
    _end_to_end(vertices,edges)
    loops=_loops(directed)
    signed=np.asarray([polygon_area(vertices[one]) for one in loops])
    euler=len(vertices)-len(edges)+len(cells)
    coverage=float(np.sum(area))
    gap=abs(float(np.sum(signed))-coverage)
    if (signed>0).sum()!=1 or gap>max(coverage*1e-10,1e-8) or euler!=2-len(loops):
        raise InputError('The surveyed conductor and its interior openings do not conserve planar sheet area.')
    triangle=vertices[cells]
    a=triangle-np.roll(triangle,1,axis=1)
    b=triangle-np.roll(triangle,-1,axis=1)
    edges_l=np.linalg.norm(a,axis=-1)
    other_l=np.linalg.norm(b,axis=-1)
    raw=np.sum(a*b,axis=-1)/(edges_l*other_l)
    min_angle=np.degrees(np.arccos(np.clip(raw,-1.,1.))).min(axis=1)
    aspect=edges_l.max(axis=1)**2/(2*area)
    return SurveyQuality(tuple(loops),signed,aspect,min_angle,euler,len(edges))


def contact_footprints(chamber,labels):
    work=chamber.electrodes
    size=chamber.terminal_count
    all_edges=chamber.boundary
    surface=np.linalg.norm(all_edges[:,0]-all_edges[:,1],axis=-1)
    outer=float(surface.sum())
    details=[]
    for i,description in enumerate(labels):
        mine=work.electrode==i
        ends=work.vertices[mine]
        spread=np.linalg.norm(work.midpoint[mine]-chamber.terminal_center[i],axis=1)
        nodes=np.unique(ends)
        graph=defaultdict(set)
        for a,b in ends:
            graph[a].add(b)
            graph[b].add(a)
        pieces=0
        visited=set()
        for start in nodes:
            if start in visited:
                continue
            pieces+=1
            stack=[start]
            while stack:
                mark=stack.pop()
                if mark in visited:
                    continue
                visited.add(mark)
                stack.extend(graph[mark]-visited)
        details.append({'electrode':description,'connected_footprint_pieces':pieces,'global_measured_length_mm':float(work.lengths[mine].sum()),
                        'length_fraction_of_survey_boundary':float(work.lengths[mine].sum()/outer),
                        'maximum_segment_midpoint_distance_mm':float(spread.max()),
                        'boundary_mesh_vertex_count':len(nodes),
                        'contact_cells':np.unique(work.owner[mine]).tolist()})
    return {'total_survey_boundary_mm':outer,'distinct_physical_terminals':size,'actual_terminal_footprints':details}
