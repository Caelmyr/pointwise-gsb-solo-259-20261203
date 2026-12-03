"""Infer the observed terminal response subspace from real four-terminal measurements."""

from dataclasses import dataclass

import numpy as np
from scipy.linalg import null_space

from .electrical import Acquisition
from .fem import channels, complex_parts
from .units import InputError, choose, real


@dataclass(frozen=True)
class TerminalBasis:
    physical: np.ndarray
    gauge: np.ndarray
    indices: tuple
    symmetric: bool

    @classmethod
    def create(cls,n,symmetric=True):
        physical=null_space(np.ones((1,n)))
        e=len(physical.T)
        indices=np.triu_indices(e) if symmetric else np.indices((e,e)).reshape(2,-1)
        return cls(physical,np.eye(e),tuple(indices),symmetric)

    @property
    def count(self):
        return self.physical.shape[1]

    def design(self,actual,pairs):
        probe=channels(len(self.physical),pairs)@self.physical
        drive=actual@self.physical
        a,b=self.indices
        result=probe[:,a]*drive[:,b]
        off=a!=b
        if self.symmetric:
            result[:,off]+=probe[:,b[off]]*drive[:,a[off]]
        return result

    def reconstruct(self,solution):
        z=np.zeros(self.gauge.shape,complex)
        a,b=self.indices
        z[a,b]=solution
        if self.symmetric:
            z[b,a]=solution
        return self.physical@z@self.physical.T

    def electrical_entries(self):
        n=len(self.physical)
        e=self.count
        a,b=self.indices
        one=np.tile(self.physical[:,a],(n,1))*np.repeat(self.physical[:,b],n,axis=0)
        if self.symmetric:
            off=a!=b
            one[:,off]+=np.tile(self.physical[:,b[off]],(n,1))*np.repeat(self.physical[:,a[off]],n,axis=0)
        return one


@dataclass(frozen=True)
class ObservedOperator:
    basis: TerminalBasis
    columns: np.ndarray
    measured_singular: np.ndarray
    solution: np.ndarray
    rank: int
    available_cutoff: float

    def estimates(self,coefficients):
        columns=np.vstack((
            np.hstack((coefficients.real,-coefficients.imag)),
            np.hstack((coefficients.imag,coefficients.real)),
        ))
        projected=columns@self.columns
        predicted=coefficients@self.solution
        represented=np.sum(projected**2,axis=1)
        weight=np.sum(columns**2,axis=1)
        fraction=represented/np.maximum(weight,1e-15)
        var=np.sum((projected/self.measured_singular)**2,axis=1)
        alpha=len(coefficients)
        return predicted,np.minimum(fraction[:alpha],fraction[alpha:]),np.sqrt(var[:alpha]+var[alpha:])

    @property
    def matrix(self):
        return self.basis.reconstruct(self.solution)


def _fit(basis,transfer,rank_filter):
    raw=basis.design(transfer.currents,transfer.pairs)
    full=np.hstack((raw,1j*raw))
    active=transfer.real_whiten_jacobian(full)
    if active.size>5_700_000:
        raise InputError('Choose a smaller capture of measured pickups for the terminal response operator.')
    left,singular,right=np.linalg.svd(active,full_matrices=False)
    keep=singular>=singular[0]*rank_filter
    if keep.sum()<4:
        raise InputError('The actual captured boundary patterns do not span a physical terminal response.')
    target=transfer.real_whiten(transfer.values)
    fit=right[keep].T@((left[:,keep].T@target)/singular[keep])
    half=len(fit)//2
    solution=fit[:half]+1j*fit[half:]
    return ObservedOperator(basis,right[keep].T,singular[keep],solution,int(keep.sum()),rank_filter)


def _held(acq,band,operator,correlated,cutoff):
    from .electrical import TransferBatch
    observed=acq.group(band,role={'held'})
    if not observed:
        return {'status':'No actually unused boundary source was observed.'}
    target=TransferBatch.create(observed,correlated)
    design=operator.basis.design(target.currents,target.pairs)
    prediction,known,error=operator.estimates(design)
    useful=known>=cutoff
    status={'holdout_source_ids':sorted({row.source for row in target.rows}),'actual_held_measurements':len(target.rows),
            'fully_supported_held_measurement_predictions':int(useful.sum()),
            'unsupported_held_measurement_predictions':int((~useful).sum()),
            'mean_supported_projection_score':float(np.mean(known))}
    if useful.any():
        status['supported_measurements']=target.select(useful).diagnostics(prediction[useful])
    rows=[]
    for item,calc,fraction,std in zip(target.rows,prediction,known,error):
        keep=fraction>=cutoff
        rows.append({'source':item.source,'pickup_index':list(item.pickup),'observed_ohms':complex_parts(item.estimate).tolist(),
                     'predicted_ohms':complex_parts(calc).tolist() if keep else None,
                     'spanned_energy_fraction':float(fraction),'fit_standard_error_ohms':float(std) if keep else None})
    return status|{'rows':rows,'status':'separately measured holdout projections resolved' if useful.any()
                   else 'no held transfer is spanned by the training operator'}


def terminal_response(archive,band,model='reciprocal',rank_cutoff=.0002,support=.985,correlated=True):
    which=choose(model,'Physical boundary response form',('reciprocal','independent-complex'))
    threshold=real(support,'Minimum supported terminal response row fraction',.7,1.)
    low=real(rank_cutoff,'Relatively supported response singular value',1e-8,.2)
    acquire=Acquisition(archive)
    transfer=acquire.batch(band,role={'training'},correlated=correlated)
    size=len(archive.electrodes)
    terminals=TerminalBasis.create(size,which=='reciprocal')
    state=_fit(terminals,transfer,low)
    weights=terminals.electrical_entries()
    expected,coverage,_=state.estimates(weights)
    geometric=coverage.reshape(size,size)
    validity=geometric>=threshold
    visible=np.where(validity,expected.real.reshape(size,size),0.)
    column_space=terminals.physical
    stored=state.matrix
    hermitian=(stored+stored.conj().T)/2
    physical=column_space.T@hermitian@column_space
    real_eigenvalues=np.linalg.eigvalsh(physical)
    full=2*len(terminals.indices[0])
    prop={'operator_spans_every_coefficient':full==state.rank,
          'minimum_real_hermitian_eigenvalue_ohm':float(real_eigenvalues.min()) if full==state.rank else None,
          'passivity':('electrically passive in observed basis' if real_eigenvalues.min()>=-1e-7 else 'full supported response is not passive')
                      if full==state.rank else 'unresolved from supported non-overlapping acquisition pairs'}
    forecast=state.basis.design(transfer.currents,transfer.pairs)@state.solution
    return {
        'physical_frequency':archive.bands[band].public(),'model':which,'real_parameter_count':full,'physical_whitened_rank':state.rank,
        'observed_training_rows':len(transfer.rows),'rank_cutoff_relative':state.available_cutoff,
        'support_energy_cutoff':threshold,'independent_contact_free_operation':True,
        'thermal_and_current_passivity_check':prop,'actual_qualified_operator_entries':int(validity.sum()),
        'operator_supported_singular_values':state.measured_singular.tolist(),
        'operator_wave_support':geometric.tolist(),'training_fit':transfer.diagnostics(forecast),
        'held':_held(acquire,band,state,correlated,threshold),
        'terminal_response_raster':{'image':visible.tolist(),'support':validity.tolist(),
                                    'source_labels':list(archive.electrodes),
                                    'terminal_labels':list(archive.electrodes),'unit':'in-phase ohms'},
        'operator_basis':'Only the component of the full terminal response identifiable by recorded voltages and currents is shown.',
    }
