"""Complex quasistatic complete-electrode model for a measured thin sheet."""

from dataclasses import dataclass

import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.linalg import splu

from .units import InputError


@dataclass(frozen=True)
class Field:
    nodes: np.ndarray
    terminals: np.ndarray
    gradients: np.ndarray
    sheet_current: np.ndarray
    contacts: np.ndarray
    circuit_error: float

    def transfer(self,pairs):
        pairs=np.asarray(pairs,dtype=int)
        return self.terminals[...,pairs[:,0]]-self.terminals[...,pairs[:,1]]


def channels(count,pairs):
    pairs=np.asarray(pairs,int)
    if pairs.ndim!=2 or pairs.shape[1]!=2 or (pairs<0).any() or (pairs>=count).any():
        raise InputError('A pair must name two actual chamber terminals.')
    if np.any(pairs[:,0]==pairs[:,1]):
        raise InputError('A physical transfer needs two distinct terminals.')
    row=np.arange(len(pairs))
    source=np.zeros((len(pairs),count))
    source[row,pairs[:,0]]=1.
    source[row,pairs[:,1]]=-1.
    return source


def complex_parts(values):
    numbers=np.asarray(values,dtype=complex)
    return np.stack((numbers.real,numbers.imag),axis=-1)


def from_parts(values):
    components=np.asarray(values)
    return components[...,0]+1j*components[...,1]


def check_drive(values,count):
    currents=np.asarray(values,complex)
    if currents.shape[-1]!=count or currents.ndim not in (1,2) or not np.isfinite(currents).all():
        raise InputError('The complete electrode model needs finite currents on every terminal.')
    scale=np.maximum(np.max(np.abs(currents),axis=-1),1e-12)
    if np.any(np.abs(currents.sum(axis=-1))>1e-8*scale) or np.any(scale<=1e-12):
        raise InputError('Actual excitation must conserve current through the measured terminals.')
    return currents


def _finite_passive(raw,count,label):
    try:
        values=np.broadcast_to(np.asarray(raw,complex),(count,))
    except ValueError as error:
        raise InputError(f'{label} must have one supported value at each physical element.') from error
    if not np.isfinite(values).all() or np.any(values.real<1e-9):
        raise InputError(f'{label} requires finite numbers with a positive real part.')
    return values


class ElectrodeModel:
    def __init__(self,chamber):
        self.chamber=chamber
        self.n=len(chamber.vertices)
        self.e=chamber.terminal_count
        self.cell_rows=np.repeat(chamber.cells,3,axis=1).reshape(-1)
        self.cell_cols=np.tile(chamber.cells,(1,3)).reshape(-1)
        self.stiffness=chamber.area[:,None,None]*np.einsum('tik,tjk->tij',chamber.gradients,chamber.gradients)
        edge=chamber.electrodes
        self.contact_nodes=np.column_stack((edge.vertices,self.n+edge.electrode))
        self.contact_rows=np.repeat(self.contact_nodes,3,axis=1).reshape(-1)
        self.contact_cols=np.tile(self.contact_nodes,(1,3)).reshape(-1)
        mass=np.array([[1/3,1/6,-.5],[1/6,1/3,-.5],[-.5,-.5,1.]])
        self.contact_form=edge.lengths[:,None,None]*mass
        physical=np.arange(self.n,self.n+self.e)
        gauge=np.full(self.e,self.n+self.e)
        self.rows=np.r_[self.cell_rows,self.contact_rows,physical,gauge]
        self.cols=np.r_[self.cell_cols,self.contact_cols,gauge,physical]

    def create(self,conductance,contact):
        gamma=_finite_passive(conductance,self.chamber.size,'Passive sheet conductance')
        z=_finite_passive(contact,self.e,'Independently supported contact impedance')
        bulk=(self.stiffness*gamma[:,None,None]).ravel()
        surface=(self.contact_form/z[self.chamber.electrodes.electrode,None,None]).ravel()
        shape=(self.n+self.e+1,)*2
        matrix=coo_matrix((np.r_[bulk,surface,np.ones(2*self.e)],(self.rows,self.cols)),shape=shape).tocsc()
        try:
            factor=splu(matrix)
        except RuntimeError as error:
            raise InputError('The chamber and independently measured contact form have no solvable finite potential.') from error
        return Potential(self,factor,gamma,z)


class Potential:
    def __init__(self,model,factor,gamma,contact):
        self.model=model
        self.factor=factor
        self.gamma=gamma
        self.contact=contact

    def potentials(self,actual):
        model=self.model
        currents=check_drive(actual,model.e)
        batch=np.atleast_2d(currents)
        rhs=np.zeros((model.n+model.e+1,len(batch)),complex)
        rhs[model.n:model.n+model.e]=batch.T
        potentials=self.factor.solve(rhs).T
        return potentials[0] if currents.ndim==1 else potentials

    def terminal(self,actual):
        return self.potentials(actual)[...,self.model.n:self.model.n+self.model.e]

    def solve(self,actual):
        model=self.model
        mesh=model.chamber
        potential=self.potentials(actual)
        ground=potential[...,:model.n]
        terminal=potential[...,model.n:model.n+model.e]
        field=np.einsum('...ti,tik->...tk',ground[...,mesh.cells],mesh.gradients)
        sheet=-self.gamma[:,None]*field
        edges=mesh.electrodes
        edge_drop=terminal[...,edges.electrode]-ground[...,edges.vertices].mean(axis=-1)
        through=edge_drop*edges.lengths/self.contact[edges.electrode]
        total=np.zeros((*through.shape[:-1],model.e),complex)
        for i,label in enumerate(edges.electrode):
            total[...,label]+=through[...,i]
        circuit_error=float(np.max(np.abs(np.asarray(actual)-total)))
        return Field(ground,terminal,field,sheet,total,circuit_error)

    def transfers(self,currents,pairs):
        terminal=self.terminal(currents)
        sense=np.asarray(pairs,dtype=int)
        return terminal[...,sense[:,0]]-terminal[...,sense[:,1]]

    def _per_observation_potential(self,currents,pairs):
        inputs=np.asarray(currents,complex)
        senses=np.asarray(pairs,int)
        if len(inputs)!=len(senses):
            raise InputError('Each measured transfer requires its own drive and sense wiring.')
        drive_values,drive_back=np.unique(inputs,axis=0,return_inverse=True)
        sense_values,sense_back=np.unique(senses,axis=0,return_inverse=True)
        first=self.potentials(drive_values)[drive_back]
        second=self.potentials(channels(self.model.e,sense_values))[sense_back]
        return first,second

    def observations(self,currents,pairs):
        inputs=np.asarray(currents,complex)
        senses=np.asarray(pairs,int)
        if len(inputs)!=len(senses):
            raise InputError('The sense pairs and input currents must correspond one to one.')
        distinct,back=np.unique(inputs,axis=0,return_inverse=True)
        goals=self.terminal(distinct)[back]
        order=np.arange(len(senses))
        return goals[order,senses[:,0]]-goals[order,senses[:,1]]

    def sensitivity(self,currents,pairs):
        first,second=self._per_observation_potential(currents,pairs)
        mesh=self.model.chamber
        drive_gradient=np.einsum('rti,tik->rtk',first[:,mesh.cells],mesh.gradients)
        sense_gradient=np.einsum('rti,tik->rtk',second[:,mesh.cells],mesh.gradients)
        return -mesh.area*np.einsum('rtk,rtk->rt',drive_gradient,sense_gradient)

    def contact_sensitivity(self,currents,pairs):
        first,second=self._per_observation_potential(currents,pairs)
        form=self.model.contact_form
        nodes=self.model.contact_nodes
        ids=self.model.chamber.electrodes.electrode
        values=np.einsum('rki,kij,rkj->rk',first[:,nodes],form,second[:,nodes])/self.contact[ids]**2
        result=np.zeros((len(first),self.model.e),complex)
        for i,terminal in enumerate(ids):
            result[:,terminal]+=values[:,i]
        return result

    def terminal_basis(self):
        count=self.model.e
        pairs=np.column_stack((np.arange(count-1),np.full(count-1,count-1)))
        injection=channels(count,pairs)
        return injection,self.transfers(injection,pairs)

    def power_budget(self,actual):
        value=np.asarray(actual,complex)
        field=self.solve(value)
        if value.ndim!=1:
            raise InputError('Choose one physical shot for its sheet dissipation budget.')
        terminal_watts=np.vdot(field.terminals,value)
        sheet_watts=np.sum(self.model.chamber.area*self.gamma*np.sum(np.abs(field.gradients)**2,axis=-1))
        edges=self.model.chamber.electrodes
        drop=field.terminals[self.model.contact_nodes[:,2]-self.model.n,None]-field.nodes[edges.vertices]
        edge_square=(np.abs(drop[:,0])**2+np.abs(drop[:,1])**2+np.real(np.conj(drop[:,0])*drop[:,1]))/3
        contact_watts=np.sum(edge_square*edges.lengths/self.contact[edges.electrode])
        return {'terminal_complex_power':complex_parts(terminal_watts).tolist(),
                'sheet_complex_power':complex_parts(sheet_watts).tolist(),
                'contact_complex_power':complex_parts(contact_watts).tolist(),
                'relative_power_closure':float(abs(terminal_watts-sheet_watts-contact_watts)/max(abs(terminal_watts),1e-20)),
                'unit':'For a 1 A current phasor, values are equivalent to impedance in ohms.'}
