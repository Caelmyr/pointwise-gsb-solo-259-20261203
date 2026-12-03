"""Correlated uncertainty from simultaneously observed terminal pickup differences."""

from collections import defaultdict
from dataclasses import dataclass

import numpy as np
from scipy.linalg import solve_triangular

from .fem import complex_parts
from .units import InputError


def _column_layout(rows):
    per_source=defaultdict(list)
    for item,row in enumerate(rows):
        per_source[row.source].append(item)
    return per_source


def _planned_covariances(rows,npair):
    volt=np.zeros((len(rows),npair))
    for j,row in enumerate(rows):
        a,b=row.pickup
        volt[j,a]=1.
        volt[j,b]=-1.
    scales=np.maximum(np.linalg.norm(volt,axis=1),1e-15)
    volts=volt/scales[:,None]
    positive=volts@volts.T
    overlap=np.empty_like(positive)
    for a,one in enumerate(rows):
        s1=set(one.repeats)
        for b in range(a+1):
            s2=set(rows[b].repeats)
            both=len(s1&s2)
            overlap[a,b]=overlap[b,a]=both/np.sqrt(len(s1)*len(s2))
    physical=np.kron(positive*overlap,np.eye(2))
    return physical


def _native_residuals(raw,whiten):
    stamps=sorted({i for one in raw for i in one.repeats})
    coords={key:i for i,key in enumerate(stamps)}
    columns=np.zeros((len(stamps),2*len(raw)))
    support=np.zeros((len(stamps),len(raw)),bool)
    for k,(entry,white) in enumerate(zip(raw,whiten)):
        target=[coords[key] for key in entry.repeats]
        wave=complex_parts(entry.voltage_waves-entry.estimate)
        delta=(white@wave.T).T
        columns[target,k*2:k*2+2]=delta
        support[target,k]=True
    return columns,support


def _correlation(matrix):
    var=np.sqrt(np.sum(matrix**2,axis=0))
    valid=var>1e-10
    norms=np.where(valid,var,1.)
    normal=matrix/norms
    result=normal.T@normal
    indices=np.arange(len(var))
    result[indices,indices]=1.
    return result


def _block_preserving(correlation):
    out=np.asarray(correlation).copy()
    first=np.arange(0,len(out),2)
    out[first,first+1]=0.
    out[first+1,first]=0.
    # Removing within-transfer terms can make unregularized sample covariance indefinite.
    low=float(np.linalg.eigvalsh(out)[0])
    if low<.03:
        mix=min(.87,max(0.,(.035-low)/(1-low)))
        out*=1.-mix
        out.flat[::len(out)+1]+=mix
    return out


def _matrix_correlation(rows,whiten,terminals):
    columns,raw_support=_native_residuals(rows,whiten)
    empirical=_block_preserving(_correlation(columns))
    physical=_planned_covariances(rows,terminals)
    actual_count=np.max(raw_support.sum(axis=0))
    raw_strength=min(.30,max(0.,(actual_count-3)*.056))
    cohere=.37*physical+raw_strength*empirical
    cohere.flat[::len(cohere)+1]+=(1.-.37-raw_strength)
    return cohere,raw_support,raw_strength


@dataclass(frozen=True)
class CorrelatedBlock:
    original_rows: np.ndarray
    flat_index: np.ndarray
    source: str
    correlation: np.ndarray
    cholesky: np.ndarray
    common_support: np.ndarray
    sample_weight: float
    maximum_overlap_fraction: float

    def apply(self,baseline):
        return solve_triangular(self.cholesky,baseline[self.flat_index],lower=True,check_finite=False)

    def summary(self):
        effective=np.linalg.eigvalsh(self.correlation)
        diag=np.eye(len(self.correlation))
        corr=self.correlation-diag
        return {'source':self.source,'simultaneous_pickup_pairs':len(self.original_rows),
                'native_repetition_union':self.common_support.shape[0],
                'native_jointly_observed_repeats':int(self.common_support.all(axis=1).sum()),
                'covariance_eigenvalue_range':[float(effective.min()),float(effective.max())],
                'largest_absolute_pickup_correlation':float(np.abs(corr).max()),
                'repeat_observation_weight':self.sample_weight,
                'largest_share_actual_repeat_fraction':self.maximum_overlap_fraction}


@dataclass(frozen=True)
class NoiseModel:
    default_whiteners: np.ndarray
    blocks: tuple

    @classmethod
    def build(cls,rows,default_whiteners):
        size=rows[0].drive.shape[0]
        groups=_column_layout(rows)
        blocks=[]
        for source,items in groups.items():
            if len(items)<2:
                continue
            if len(items)>250:
                raise InputError('A simultaneous noise block exceeds the maximum physical pickup geometry.')
            local=tuple(rows[i] for i in items)
            order=np.asarray(items)
            theta=default_whiteners[order]
            matrix,support,weight=_matrix_correlation(local,theta,size)
            entry=np.column_stack((2*order,2*order+1)).reshape(-1)
            repeats=tuple(set(item.repeats) for item in local)
            overlap=max(len(a&b)/max(len(a|b),1) for i,a in enumerate(repeats) for b in repeats[:i])
            blocks.append(CorrelatedBlock(order,entry,source,matrix,np.linalg.cholesky(matrix),support,weight,float(overlap)))
        return cls(default_whiteners,tuple(blocks))

    def _blocks(self,values):
        if not self.blocks:
            return values
        shaped=values.copy()
        for block in self.blocks:
            shaped[block.flat_index]=block.apply(values)
        return shaped

    def apply(self,complex_vector):
        original=np.einsum('rij,rj->ri',self.default_whiteners,complex_parts(complex_vector)).reshape(-1)
        return self._blocks(original)

    def apply_jacobian(self,complex_matrix):
        actual=np.moveaxis(complex_parts(complex_matrix),-1,1)
        independently_weighted=np.einsum('rij,rjc->ric',self.default_whiteners,actual)
        return self._blocks(independently_weighted.reshape(2*len(complex_matrix),-1))

    def public(self):
        sources=[block.summary() for block in self.blocks]
        actual=len(self.default_whiteners)
        return {
            'effective_wave_covariance_model':'recorded-correlated' if sources else 'no supported correlated block',
            'same_acquisition_covariance_block_count':len(sources),
            'rows_physically_linked_by_common_terminal_or_shot':sum(row['simultaneous_pickup_pairs'] for row in sources),
            'available_electrical_rows':actual,'simultaneous_source_noise':sources,
            'basis':'Independently normalized local I/Q noise, followed by shrinkage of the actual overlapping source-shot deviations '
                    'and the signed measured shared pickup arrangement.',
        }


def noise_audit(batch,source=None):
    noise=batch.noise_model
    summary=noise.public()
    if source is None:
        return summary
    selection=next((item for item in noise.blocks if item.source==source),None)
    if selection is None:
        raise InputError('The selected physical source has no simultaneous independent pickup block to inspect.')
    indices=selection.original_rows
    values=batch.values[indices]
    measured=complex_parts(values)
    projected=noise.apply(batch.values)[selection.flat_index].reshape(-1,2)
    terminals=[list(batch.rows[one].pickup) for one in indices]
    spectrum=np.linalg.eigvalsh(selection.correlation)
    local={'source':source,'correlation':selection.correlation.tolist(),'explicit_pickup_order':terminals,
           'actual_repetition_support_matrix':selection.common_support.tolist(),
           'observed_transfer_IQ_ohms':measured.tolist(),'deviation_scaled_IQ_at_zero_prediction':projected.tolist(),
           'matrix_rank':int(np.linalg.matrix_rank(selection.correlation)),
           'covariance_condition':float(spectrum[-1]/spectrum[0])}
    return summary|{'selected_noise_block':local}
