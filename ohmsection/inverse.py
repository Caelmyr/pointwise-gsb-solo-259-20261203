"""Bounded, regularized sheet reconstruction using actual complex transfer observations."""

from dataclasses import dataclass

import numpy as np
from scipy.linalg import cho_factor, cho_solve
from scipy.sparse import block_diag, diags, eye, vstack
from scipy.sparse.linalg import LinearOperator, lsmr

from .contact import contact_source
from .electrical import Acquisition
from .fem import ElectrodeModel, complex_parts
from .topology import Chamber
from .units import InputError, choose, integral, mapping, real


MAX_SOLVE_ROWS=1700
MAX_ACTIVE_CELLS=1300


@dataclass(frozen=True)
class Region:
    lower: tuple
    upper: tuple

    @classmethod
    def read(cls,option):
        if option is None:
            return None
        row=mapping(option,'Reconstruction coordinates')
        axes=[real(row.get(key),f'Physical reconstruction coordinate {key}',-1e5,1e5)
              for key in ('x_min_mm','y_min_mm','x_max_mm','y_max_mm')]
        if axes[0]>=axes[2] or axes[1]>=axes[3]:
            raise InputError('The selected reconstruction box must have positive sheet width and height.')
        return cls(tuple(axes[:2]),tuple(axes[2:]))

    def select(self,chamber):
        return ((chamber.centers>=self.lower)&(chamber.centers<=self.upper)).all(axis=1)

    def public(self):
        return dict(zip(('x_min_mm','y_min_mm','x_max_mm','y_max_mm'),self.lower+self.upper))


@dataclass(frozen=True)
class SolveOptions:
    prior_strength: float
    iterations: int
    component: str
    real_low: float
    real_high: float
    imaginary_high: float
    region: Region | None
    minimum_repeats: int
    only_sources: tuple | None
    raster_width: int
    correlated: bool

    @classmethod
    def read(cls,raw=None):
        raw=mapping(raw or {},'Normal reconstruction settings')
        supported=None
        if raw.get('training_sources') is not None:
            selected=raw['training_sources']
            if not isinstance(selected,list) or not selected or len(selected)>72 or any(not isinstance(key,str) for key in selected):
                raise InputError('A supported source list must name one or more captured training drives.')
            supported=tuple(dict.fromkeys(selected))
        low=real(raw.get('real_min_s',.03),'Minimum sheet conductance in S per square',1e-5,1000.)
        high=real(raw.get('real_max_s',4.5),'Maximum sheet conductance in S per square',1e-5,1e4)
        if high<=low:
            raise InputError('Maximum sheet conductance must exceed the minimum.')
        return cls(
            real(raw.get('prior_strength',.22),'Physical smoothing strength',.002,12.),
            integral(raw.get('iterations',4),'Nonlinear updates',1,12),
            choose(raw.get('component','complex'),'Electrical component model',('complex','conductive-only')),
            low,high,real(raw.get('imaginary_max_s',4.5),'Passive susceptance bound in S per square',.001,1e4),
            Region.read(raw.get('region')),
            integral(raw.get('minimum_repeats',2),'Required supporting repeated blocks',1,40),supported,
            integral(raw.get('raster_width',84),'Physical raster resolution',30,220),
            choose(raw.get('noise_model','pair-covariance'),'Pickup noise modeling',('pair-covariance','recorded-correlated'))=='recorded-correlated')

    def cells(self,chamber):
        active=np.ones(chamber.size,bool) if self.region is None else self.region.select(chamber)
        if active.sum()<6:
            raise InputError('The reconstruction region needs six or more actual surveyed triangles.')
        if active.sum()>MAX_ACTIVE_CELLS:
            raise InputError(f'Choose a region of at most {MAX_ACTIVE_CELLS} actual triangle cells for reconstruction.')
        return active

    def public(self):
        return {'prior_strength':self.prior_strength,'iterations':self.iterations,'component':self.component,
                'real_min_s':self.real_low,'real_max_s':self.real_high,'imaginary_max_s':self.imaginary_high,
                'region':None if self.region is None else self.region.public(),'training_sources':self.only_sources,
                'minimum_repeats':self.minimum_repeats,'raster_width':self.raster_width,
                'noise_model':'recorded-correlated' if self.correlated else 'pair-covariance'}


@dataclass(frozen=True)
class LinearState:
    transfer: object
    model: object
    contact: object
    seed: np.ndarray
    active: np.ndarray
    center: np.ndarray
    penalty: object
    regularization: float
    policy: SolveOptions
    row_complex: np.ndarray
    original_jacobian: np.ndarray

    @property
    def shape(self):
        return len(self.center)

    @property
    def count(self):
        return int(self.active.sum())

    @property
    def supports_reactive(self):
        return self.policy.component=='complex'

    def parameterize(self,grid):
        component=grid[self.active]
        if self.supports_reactive:
            return np.r_[component.real,component.imag]
        return component.real.copy()

    def to_grid(self,x):
        gamma=self.seed.copy()
        if self.supports_reactive:
            gamma[self.active]=x[:self.count]+1j*x[self.count:]
        else:
            gamma[self.active]=x
        return gamma

    def update(self,trial):
        changed=np.asarray(trial).copy()
        changed[:self.count]=np.clip(changed[:self.count],self.policy.real_low,self.policy.real_high)
        if self.supports_reactive:
            changed[self.count:]=np.clip(changed[self.count:],0,self.policy.imaginary_high)
        return changed

    def ridge(self,delta):
        return self.regularization*(self.penalty@delta)

    def taken(self,value):
        gamma=self.to_grid(value)
        potential=self.model.create(gamma,self.contact.impedance)
        predicted=potential.observations(self.transfer.currents,self.transfer.pairs)
        residual=self.transfer.real_whiten(self.transfer.values-predicted)
        return gamma,potential,predicted,residual

    def jacobian(self,potential):
        raw=potential.sensitivity(self.transfer.currents,self.transfer.pairs)[:,self.active]
        both=np.concatenate((raw,1j*raw),axis=1) if self.supports_reactive else raw
        return self.transfer.real_whiten_jacobian(both)

    def step(self,jac,misfit,parameter):
        residual=np.r_[misfit,-self.ridge(parameter-self.center)]
        return linear_step(jac,self.penalty,self.regularization,residual)

    def objective(self,misfit,parameter):
        untargeted=self.ridge(parameter-self.center)
        robust=np.sqrt(1+np.square(misfit/4))-1
        return float(32*robust.sum()+np.dot(untargeted,untargeted))


def _training(archive,band,options):
    source_ids={one.id for one in archive.drives if one.use=='training'}
    if options.only_sources is not None and not set(options.only_sources)<=source_ids:
        raise InputError('Only original training excitations can be used for reconstructing the sheet.')
    acquisition=Acquisition(archive)
    use=acquisition.batch(band,role={'training'},minimum=options.minimum_repeats,sources=options.only_sources,correlated=options.correlated)
    if len(use.rows)<12 or len({row.source for row in use.rows})<3:
        raise InputError('Reconstruction needs at least 12 physical transfer differences across three supported training sources.')
    if len(use.rows)>MAX_SOLVE_ROWS:
        raise InputError(f'Choose no more than {MAX_SOLVE_ROWS} actual transfer differences per reconstruction.')
    return use,acquisition


def spatial_penalty(chamber,active,components):
    cut=chamber.total_variation_rows()[:,active]
    n=int(active.sum())
    prior=vstack((cut,eye(n,format='csr')*.105),format='csr')
    return block_diag([prior]*components,format='csr')


def build_state(archive,band,options,reference_contact=None,seed=None):
    chamber=Chamber.from_archive(archive)
    active=options.cells(chamber)
    model=ElectrodeModel(chamber)
    transfer,acquisition=_training(archive,band,options)
    contact=contact_source(archive,band,reference_contact)
    measured_z=contact.checked()
    initial=archive.reference.gamma(archive.bands[band].physical_hz) if seed is None else seed
    gamma=np.broadcast_to(np.asarray(initial,complex),(chamber.size,)).copy()
    gamma.real=np.clip(gamma.real,options.real_low,options.real_high)
    gamma.imag=np.clip(gamma.imag,0,options.imaginary_high)
    if options.component=='conductive-only':
        gamma.imag=0.
    potential=model.create(gamma,measured_z)
    predicted=potential.observations(transfer.currents,transfer.pairs)
    complex_jac=potential.sensitivity(transfer.currents,transfer.pairs)[:,active]
    two=options.component=='complex'
    include=np.concatenate((complex_jac,1j*complex_jac),axis=1) if two else complex_jac
    jac=transfer.real_whiten_jacobian(include)
    center=np.r_[gamma[active].real,gamma[active].imag] if two else gamma[active].real.copy()
    norms=np.linalg.norm(jac,axis=0)
    regularization=max(float(np.median(norms))*options.prior_strength,1e-8)
    penalty=spatial_penalty(chamber,active,int(two)+1)
    return LinearState(transfer,model,contact,gamma,active,center,penalty,regularization,options,predicted,jac),acquisition


def huber_weights(residual,floor=4.):
    return np.power(1+(residual/floor)**2,-.25)


def linear_step(jac,penalty,strength,rhs):
    m,cols=jac.shape
    if cols<=1050:
        form=jac.T@jac+strength**2*(penalty.T@penalty).toarray()
        form.flat[::cols+1]+=max(np.median(np.diag(form))*1e-11,1e-14)
        dual=jac.T@rhs[:m]+strength*(penalty.T@rhs[m:])
        return cho_solve(cho_factor(form,check_finite=False),dual,check_finite=False)
    def forward(vec):
        return np.r_[jac@vec,strength*(penalty@vec)]
    def transpose(vec):
        return jac.T@vec[:m]+strength*(penalty.T@vec[m:])
    operator=LinearOperator((m+penalty.shape[0],cols),matvec=forward,rmatvec=transpose,dtype=float)
    return lsmr(operator,rhs,atol=1e-6,btol=1e-6,maxiter=450)[0]


def diagnose_held(acquisition,band,held_model,minimum,correlated=False):
    rows=acquisition.group(band,role={'held'},minimum=minimum)
    if not rows:
        return {'status':'not enough independent held source support','held_count':0}
    from .electrical import TransferBatch
    transfer=TransferBatch.create(rows,correlated)
    actual=held_model.observations(transfer.currents,transfer.pairs)
    log=transfer.diagnostics(actual)
    status='consistent with holdout noise' if log['whitened_RMS_per_component']<=3.5 else 'residual exceeds held noise'
    return log|{'status':status,'held_count':len(rows),'held_source_ids':sorted({row.source for row in rows})}


@dataclass(frozen=True)
class Reconstruction:
    conductance: np.ndarray
    active: np.ndarray
    response: np.ndarray
    log: list
    coverage: np.ndarray
    chamber: Chamber
    summary: dict

    def raster(self,width):
        image=self.chamber.raster(width)
        gamma,support=image.from_cells(self.conductance,self.active)
        strength,_=image.from_cells(self.coverage,self.active)
        return image.public()|{
            'conductance_s':gamma.real.tolist(),'susceptance_s':gamma.imag.tolist(),'support':support.tolist(),
            'source_reach_relative':strength.tolist(),
        }

    def public(self,width):
        return self.summary|{
            'raster':self.raster(width),'log':self.log,
            'triangles':{'center_mm':self.chamber.centers.tolist(),'area_mm2':self.chamber.area.tolist(),
                         'sheet_admittance_s':complex_parts(self.conductance).tolist(),'support':self.active.tolist(),
                         'source_reach_relative':self.coverage.tolist()},
        }


def _relative_reach(jacobian,state):
    target=np.linalg.norm(jacobian[:,:state.count],axis=0)
    scale=max(float(np.percentile(target,90)),1e-15)
    out=np.zeros(state.model.chamber.size)
    out[state.active]=target/scale
    return out


def _gamma_summary(gamma,mask,chamber):
    chosen=gamma[mask]
    weighted=chamber.area[mask]
    return {'supported_cell_count':int(mask.sum()),'supported_area_mm2':float(weighted.sum()),
            'conductivity_range_s_per_square':[float(chosen.real.min()),float(chosen.real.max())],
            'frequency_susceptance_range_s_per_square':[float(chosen.imag.min()),float(chosen.imag.max())],
            'area_weighted_sheet_admittance_s':complex_parts(np.sum(weighted*chosen)/weighted.sum()).tolist()}


def nonlinear(archive,band,options=None,reference_contact=None,seed=None):
    policy=SolveOptions.read(options)
    state,acquisition=build_state(archive,band,policy,reference_contact,seed)
    parameter=state.center.copy()
    gamma,potential,response,residual=state.taken(parameter)
    log=[]
    for iteration in range(policy.iterations):
        jac=state.original_jacobian if iteration==0 else state.jacobian(potential)
        weight=huber_weights(residual)
        update=state.step(jac*weight[:,None],residual*weight,parameter)
        merit=state.objective(residual,parameter)
        accepted=None
        for fraction in (1.,.5,.25,.125,.0625):
            possible=state.update(parameter+update*fraction)
            trial=state.taken(possible)
            cost=state.objective(trial[-1],possible)
            if cost<merit:
                accepted=(fraction,possible,trial,cost)
                break
        gate=accepted is not None
        physical_rms=float(np.sqrt(np.mean(abs(state.transfer.values-response)**2)))
        log.append({'iteration':iteration+1,'physical_training_RMS_ohms':physical_rms,
                    'whitened_training_RMS':float(np.sqrt(np.mean(residual**2))),
                    'step_norm_s':float(np.linalg.norm(update)),'objective_before':merit,
                    'objective_after':None if not gate else accepted[3],'accepted_step_scale':None if not gate else accepted[0]})
        if not gate:
            break
        _,parameter,(gamma,potential,response,residual),_=accepted
        if np.linalg.norm(update)/max(np.linalg.norm(parameter),1e-10)<1e-5:
            break
    chamber=state.model.chamber
    reach=_relative_reach(state.jacobian(potential),state)
    detail={
        'model':'bounded nonlinear complete electrode reconstruction','frequency':archive.bands[band].public(),
        'geometry_sha256':archive.geometry_hash,'parameters':policy.public(),
        'contact_evidence':state.contact.public(archive.electrodes),'training':state.transfer.diagnostics(response),
        'held':diagnose_held(acquisition,band,potential,policy.minimum_repeats,policy.correlated),
        'effective_prior_weight':state.regularization,
        'basis_summary':_gamma_summary(gamma,state.active,chamber),
        'at_conductance_bound_count':int(((gamma.real<=policy.real_low)|(gamma.real>=policy.real_high))[state.active].sum()),
        'reach_note':'Relative column norm of the whitened current and voltage sensitivity. It does not itself establish uniqueness.',
        'training_sources':sorted({row.source for row in state.transfer.rows}),
    }
    return Reconstruction(gamma,state.active,response,log,reach,chamber,detail)
