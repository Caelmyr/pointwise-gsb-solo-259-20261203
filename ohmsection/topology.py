"""Surveyed chamber topology, its finite electrode edges and a physical raster."""
from dataclasses import dataclass
from collections import defaultdict

import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components

from .units import InputError
from .mesh_quality import SurveyQuality, contact_footprints, quality_geometry


@dataclass(frozen=True)
class EdgeTable:
    vertices: np.ndarray
    electrode: np.ndarray
    lengths: np.ndarray
    midpoint: np.ndarray
    owner: np.ndarray

    def integral_by_electrode(self,values,count):
        return np.bincount(self.electrode,weights=np.asarray(values),minlength=count)

    def samples(self,vertices):
        return np.asarray(vertices)[self.vertices].mean(axis=1)


@dataclass(frozen=True)
class Raster:
    x: np.ndarray
    y: np.ndarray
    owner: np.ndarray
    weights: np.ndarray

    @property
    def support(self):
        return self.owner>=0

    def from_cells(self,values,support=None):
        source=np.asarray(values)
        valid=self.support.copy()
        valid[self.support] &= True if support is None else np.asarray(support)[self.owner[self.support]]
        image=np.zeros(self.owner.shape,dtype=source.dtype)
        image[valid]=source[self.owner[valid]]
        return image,valid

    def from_nodes(self,values,cells):
        source=np.asarray(values)
        valid=self.support
        image=np.zeros(self.owner.shape,dtype=source.dtype)
        image[valid]=(source[cells[self.owner[valid]]]*self.weights[valid]).sum(axis=-1)
        return image,valid

    def public(self):
        return {'x_mm':self.x.tolist(),'y_mm':self.y.tolist(),'width':len(self.x),'height':len(self.y)}


def signed_determinant(vertices,cells):
    p=vertices[cells]
    first=p[:,1]-p[:,0]
    second=p[:,2]-p[:,0]
    return first[:,0]*second[:,1] - first[:,1]*second[:,0]


def _geometry(vertices,cells):
    determinants=signed_determinant(vertices,cells)
    span=float(np.linalg.norm(np.ptp(vertices,axis=0)))
    if span<.05:
        raise InputError('The chamber survey does not enclose a physical planar area.')
    if np.any(np.abs(determinants)<=max(span**2*1e-10,1e-11)):
        raise InputError('The chamber cannot contain collapsed or nearly flat triangles.')
    if np.any(determinants<0):
        cells=cells.copy()
        reverse=determinants<0
        cells[reverse,1],cells[reverse,2]=cells[reverse,2].copy(),cells[reverse,1].copy()
        determinants=np.abs(determinants)
    points=vertices[cells]
    x=points[:,:,0]
    y=points[:,:,1]
    gradients=np.stack((np.roll(y,-1,axis=1)-np.roll(y,1,axis=1),
                        np.roll(x,1,axis=1)-np.roll(x,-1,axis=1)),axis=-1)
    gradients/=determinants[:,None,None]
    return cells,determinants/2,points.mean(axis=1),gradients


def _edge_incidence(cells):
    incidence=defaultdict(list)
    for cell,triangle in enumerate(cells):
        for a,b in zip(triangle,np.roll(triangle,-1)):
            incidence[tuple(sorted((int(a),int(b))))].append(cell)
    if any(len(items)>2 for items in incidence.values()):
        raise InputError('An edge in the chamber survey belongs to more than two triangles.')
    return incidence


def _check_mesh(vertices,cells):
    if len(np.unique(vertices,axis=0))!=len(vertices):
        raise InputError('Survey coordinates contain duplicate vertices.')
    if cells.min()<0 or cells.max()>=len(vertices):
        raise InputError('A triangle references a vertex outside the chamber survey.')
    unordered=np.sort(cells,axis=1)
    if np.any(unordered[:,0]==unordered[:,1]) or np.any(unordered[:,1]==unordered[:,2]):
        raise InputError('Each chamber triangle must contain three distinct vertices.')
    if len(np.unique(unordered,axis=0))!=len(cells):
        raise InputError('Duplicate cells would count the sheet area more than once.')
    incident=np.unique(cells)
    if len(incident)!=len(vertices):
        raise InputError('Every surveyed chamber vertex must enter the sheet triangulation.')


def _sheet_connectivity(incidence,count):
    adjacent=np.asarray([owners for owners in incidence.values() if len(owners)==2],dtype=int)
    if not len(adjacent):
        raise InputError('The sheet has no physically contiguous triangle edges.')
    row=adjacent.reshape(-1)
    col=adjacent[:,::-1].reshape(-1)
    matrix=coo_matrix((np.ones(len(row)),(row,col)),shape=(count,count)).tocsr()
    if connected_components(matrix,return_labels=False,directed=False)!=1:
        raise InputError('The chamber mesh must be one connected conducting sheet.')
    return matrix


def _electrode_edges(vertices,declared,incidence,count):
    paired=np.sort(np.asarray(declared[:,:2],dtype=int),axis=1)
    if paired.min()<0 or paired.max()>=len(vertices) or np.any(paired[:,0]==paired[:,1]):
        raise InputError('An electrode edge has an invalid surveyed endpoint.')
    ids=np.asarray(declared[:,2],int)
    if ids.min()<0 or ids.max()>=count:
        raise InputError('An electrode edge is outside the terminal list.')
    if len(np.unique(paired,axis=0))!=len(paired):
        raise InputError('Electrode supports must not claim the same finite boundary edge.')
    owner=[]
    for edge in paired:
        members=incidence.get(tuple(edge),())
        if len(members)!=1:
            raise InputError('Each finite contact edge must lie on the actual chamber boundary.')
        owner.append(members[0])
    endpoint=vertices[paired]
    lengths=np.linalg.norm(endpoint[:,0]-endpoint[:,1],axis=1)
    if np.any(np.bincount(ids,weights=lengths,minlength=count)<=0):
        raise InputError('Every terminal needs positive surveyed finite contact length.')
    return EdgeTable(paired,ids,lengths,endpoint.mean(axis=1),np.asarray(owner))


@dataclass(frozen=True)
class Chamber:
    vertices: np.ndarray
    cells: np.ndarray
    area: np.ndarray
    centers: np.ndarray
    gradients: np.ndarray
    electrodes: EdgeTable
    neighbors: object
    coast: np.ndarray
    terminal_length: np.ndarray
    terminal_center: np.ndarray
    terminal_count: int
    quality: SurveyQuality

    @classmethod
    def from_archive(cls,archive):
        vertices=np.asarray(archive.arrays['vertices_mm'],dtype=float)
        cells=np.asarray(archive.arrays['triangles'],dtype=int)
        declared=archive.arrays['boundary_edges']
        return cls.create(vertices,cells,declared,len(archive.electrodes))

    @classmethod
    def create(cls,vertices,cells,declared,count):
        _check_mesh(vertices,cells)
        cells,area,centers,gradients=_geometry(vertices,cells)
        incidence=_edge_incidence(cells)
        graph=_sheet_connectivity(incidence,len(cells))
        coast=np.asarray([edge for edge,owners in incidence.items() if len(owners)==1])
        quality=quality_geometry(vertices,cells,area)
        edges=_electrode_edges(vertices,declared,incidence,count)
        terminal_length=edges.integral_by_electrode(edges.lengths,count)
        terminal_center=np.stack([edges.integral_by_electrode(edges.lengths*edges.midpoint[:,d],count)
                                  for d in range(2)],axis=1)/terminal_length[:,None]
        return cls(vertices,cells,area,centers,gradients,edges,graph,coast,terminal_length,terminal_center,count,quality)

    @property
    def size(self):
        return len(self.cells)

    @property
    def boundary(self):
        return self.vertices[self.coast]

    @property
    def extent(self):
        return np.stack((self.vertices.min(axis=0),self.vertices.max(axis=0)))

    def raster(self,width=88,height=None):
        lower,upper=self.extent
        width=int(width)
        if height is None:
            height=max(24,int(np.ceil(width*(upper[1]-lower[1])/(upper[0]-lower[0]))))
        if not 12<=width<=280 or not 12<=height<=280:
            raise InputError('Choose a sheet raster from 12 through 280 cells per side.')
        dx,dy=(upper-lower)/[width,height]
        x=lower[0]+dx*(0.5+np.arange(width))
        y=lower[1]+dy*(0.5+np.arange(height))
        owner=np.full((height,width),-1,dtype=int)
        weights=np.zeros((height,width,3))
        vertices=self.vertices[self.cells]
        for index,tri in enumerate(vertices):
            left=np.searchsorted(x,tri[:,0].min()-1e-10)
            right=np.searchsorted(x,tri[:,0].max()+1e-10,side='right')
            bottom=np.searchsorted(y,tri[:,1].min()-1e-10)
            top=np.searchsorted(y,tri[:,1].max()+1e-10,side='right')
            if left>=right or bottom>=top:
                continue
            xx,yy=np.meshgrid(x[left:right]-tri[0,0],y[bottom:top]-tri[0,1])
            grad=self.gradients[index]
            bx=xx*grad[1,0]+yy*grad[1,1]
            by=xx*grad[2,0]+yy*grad[2,1]
            weight=np.stack((1-bx-by,bx,by),axis=-1)
            target=owner[bottom:top,left:right]
            inside=(weight.min(axis=-1)>=-1e-10)&(target<0)
            target[inside]=index
            weights[bottom:top,left:right][inside]=weight[inside]
        return Raster(x,y,owner,weights)

    def total_variation_rows(self):
        row,col=self.neighbors.nonzero()
        once=row<col
        row,col=row[once],col[once]
        distance=np.linalg.norm(self.centers[row]-self.centers[col],axis=1)
        median=float(np.median(distance))
        weights=np.sqrt(median/np.maximum(distance,median/5))
        count=np.arange(len(row))
        return coo_matrix((np.r_[weights,-weights],(np.r_[count,count],np.r_[row,col])),
                          shape=(len(count),self.size)).tocsr()

    def public(self,terminal_ids):
        return {
            'vertices_mm':self.vertices.tolist(),'triangles':self.cells.tolist(),
            'triangle_area_mm2':self.area.tolist(),'area_mm2':float(self.area.sum()),
            'boundary_edges':self.coast.tolist(),'extent_mm':self.extent.tolist(),
            'geometry_quality':self.quality.public(self),'finite_contact_footprints':contact_footprints(self,terminal_ids),
            'contacts':[{'id':name,'center_mm':self.terminal_center[i].tolist(),
                         'length_mm':float(self.terminal_length[i]),
                         'edges':self.electrodes.vertices[self.electrodes.electrode==i].tolist()}
                        for i,name in enumerate(terminal_ids)],
        }
