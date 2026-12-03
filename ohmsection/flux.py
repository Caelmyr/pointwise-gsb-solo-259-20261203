"""Finite electrode boundary flux and independently observed source balance."""

from dataclasses import dataclass

import numpy as np

from .fem import complex_parts
from .units import InputError


@dataclass(frozen=True)
class EdgeProfile:
    coordinate: np.ndarray
    length: np.ndarray
    current: np.ndarray
    density_start: np.ndarray
    density_end: np.ndarray
    electrode: np.ndarray

    @classmethod
    def calculate(cls,chamber,fields,impedance):
        edge=chamber.electrodes
        potentials=fields.nodes[edge.vertices]
        terminal=fields.terminals[edge.electrode,None]
        leading,trailing=((terminal-potentials)/impedance[edge.electrode,None]).T
        current=edge.lengths*(leading+trailing)/2
        return cls(edge.midpoint,edge.lengths,current,leading,trailing,edge.electrode)

    def currents(self,n):
        return np.bincount(self.electrode,self.current.real,minlength=n)+1j*np.bincount(
            self.electrode,self.current.imag,minlength=n)

    def selected(self,terminal):
        ready=self.electrode==terminal
        if not ready.any():
            raise InputError('The selected survey terminal cannot provide a real boundary flux measurement.')
        return type(self)(self.coordinate[ready],self.length[ready],self.current[ready],self.density_start[ready],
                          self.density_end[ready],self.electrode[ready])

    def report(self):
        return [{'survey_midpoint_mm':xy.tolist(),'physical_edge_length_mm':float(length),
                 'surface_integrated_flux_a_per_normalized_a':complex_parts(net).tolist(),
                 'endpoint_inward_flux_a_mm_per_normalized_a':complex_parts([a,b]).tolist(),
                 'endpoint_flux_changes_sign':bool(a.real*b.real<0)}
                for xy,length,net,a,b in zip(self.coordinate,self.length,self.current,self.density_start,self.density_end)]

    @property
    def integrated_absolute_current(self):
        a=self.density_start.real
        b=self.density_end.real
        changes=a*b<0
        fixed=(abs(a)+abs(b))*.5
        result=fixed.copy()
        denominator=np.maximum(abs(a-b),1e-20)
        result[changes]=(a[changes]**2+b[changes]**2)/(2*denominator[changes])
        return result*self.length


def _coordinate_path(segments,directed):
    attached={}
    for local,(a,b) in enumerate(segments):
        if a not in attached:
            attached[a]=[]
        if b not in attached:
            attached[b]=[]
        attached[a].append((local,b))
        attached[b].append((local,a))
    order=[]
    visited=set()
    for first in sorted(attached,key=lambda one: (len(attached[one])!=1,one)):
        for place,_ in attached[first]:
            if place in visited:
                continue
            lineage=[]
            start=first
            previous=first
            while True:
                candidates=[entry for entry in attached[previous] if entry[0] not in visited]
                if not candidates:
                    break
                index,through=candidates[0]
                visited.add(index)
                onward=directed[index][0]==previous
                lineage.append((index,onward))
                previous=through
            if lineage:
                order.append((start,previous,lineage))
    return order


def _draw_paths(chamber,profile,selector):
    all_edges=chamber.electrodes.vertices[selector]
    visited=[]
    for initial,final,parts in _coordinate_path(all_edges,all_edges):
        walking=0.
        physical=[]
        for local,forward in parts:
            step=profile.length[local]
            edges=profile.density_start[local],profile.density_end[local]
            a,b=edges if forward else edges[::-1]
            physical.append({'from_boundary_distance_mm':walking,'through_boundary_distance_mm':float(walking+step),
                             'start_normal_flux_iq_a_per_mm':complex_parts(a).tolist(),
                             'end_normal_flux_iq_a_per_mm':complex_parts(b).tolist()})
            walking+=step
        visited.append({'path_begin_mm':chamber.vertices[initial].tolist(),'path_end_mm':chamber.vertices[final].tolist(),
                        'independent_path_length_mm':float(walking),'samples_of_normal_current':physical})
    return visited


def _range_value(density):
    real=np.r_[density.density_start.real,density.density_end.real]
    phase_independent=np.abs(np.r_[density.density_start,density.density_end])
    return {'signed_inphase_current_density_limits_a_per_mm':[float(real.min()),float(real.max())],
            'largest_complex_inward_current_density_a_per_mm':float(phase_independent.max())}


def boundary_flux_report(archive,chamber,fields,contact,observed):
    """Compare terminal-integrated current with the independent measured drive."""
    selected=observed.accepted
    if selected.sum()<2:
        raise InputError('Boundary flux requires two properly recorded simultaneous current phasors.')
    extent=EdgeProfile.calculate(chamber,fields,contact.checked())
    total=extent.currents(chamber.terminal_count)
    measured=observed.unit_current[selected]
    actual=measured.mean(axis=0)
    code=[]
    for i,name in enumerate(archive.electrodes):
        present=extent.electrode==i
        raw=extent.selected(i)
        mean=actual[i]
        fitted=total[i]
        signed=float(np.sum(raw.current.real))
        absolute=float(np.sum(raw.integrated_absolute_current))
        withdrawal=max((absolute-abs(signed))/2,0.)
        code.append({
            'terminal':name,'measured_contact_length_mm':float(raw.length.sum()),
            'actual_source_IQ_a_per_normalized_a':complex_parts(mean).tolist(),
            'finite_model_return_IQ_a_per_normalized_a':complex_parts(fitted).tolist(),
            'terminal_closure_error_a_per_normalized_a':float(abs(fitted-mean)),
            'native_IQ_source_spread_a_per_normalized_a':float(np.sqrt(np.mean(abs(measured[:,i]-mean)**2))),
            'both_direction_in_phase_exchange_a_per_normalized_a':withdrawal,
            'finite_region_signed_inphase_flux_a_per_normalized_a':signed,
            'finite_region_unsigned_inphase_flux_a_per_normalized_a':absolute,
            'integrated_current_on_surveyed_edges':raw.report(),
            'boundary_paths':_draw_paths(chamber,raw,present),
        }|_range_value(raw))
    mismatch=total-actual
    source=np.max(np.abs(actual))
    return {'profile_basis':'Piecewise linear normal current on the surveyed finite-contact edges.',
            'unit':'Current per 1 A of actual normalized excitation.',
            'repetitions':np.flatnonzero(selected).tolist(),'terminal_profiles':code,
            'global_model_net_flow_iq':complex_parts(np.sum(total)).tolist(),
            'global_measured_net_flow_iq':complex_parts(np.sum(actual)).tolist(),
            'maximum_relative_terminal_closure_error':float(abs(mismatch).max()/max(source,1e-20)),
            'electrodes_with_local_sign_reversal':[row['terminal'] for row in code
                                                if row['both_direction_in_phase_exchange_a_per_normalized_a']>1e-9]}
