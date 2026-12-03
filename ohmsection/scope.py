"""Scope phasors on individual original clocks, with measured and withheld support."""

import numpy as np

from .fem import complex_parts
from .units import InputError, integral, mapping, real


def trace_raw(archive,limit=950):
    expected=('wave_seconds','wave_adc','wave_support')
    if not all(key in archive.arrays for key in expected):
        raise InputError('This original has no actual raw two-clock oscilloscope record.')
    size=integral(limit,'Maximum displayed support samples',100,3500)
    time,adc,physical=(archive.arrays[key] for key in expected)
    down=max(1,int(np.ceil(len(time)/size)))
    volts,current=archive.recorder.voltage_mv_per_adu,archive.recorder.current_ma_per_adu
    original=physical & (np.abs(adc.astype(int))<archive.recorder.max_code)
    result=[]
    for slot,(channel,scale) in enumerate((('voltage',volts),('current',current))):
        view=adc[::down,slot]
        present=original[::down,slot]
        result.append({'role':channel,'original_clock_s':time[::down,slot].tolist(),
                       'native_adc':view.tolist(),'physical_values':(view*scale).tolist(),
                       'actual_support':present.tolist(),'original_support_count':int(original[:,slot].sum()),
                       'original_samples':len(adc),'first_read_s':float(time[0,slot]),'last_read_s':float(time[-1,slot]),
                       'display_decimation':down,'unit':'mV' if slot==0 else 'mA'})
    return {'channels':result,'archive':archive.id,'sample_count':len(time)}


def _orthogonal(t,frequency,harmonics,epoch):
    delta=t-epoch
    scale=max(float(np.ptp(t))/2,1e-9)
    phase=2*np.pi*frequency*delta
    stages=np.arange(1,harmonics+1)
    rad=phase[:,None]*stages
    return np.column_stack((np.ones(len(t)),delta/scale,np.cos(rad),np.sin(rad)))


def _fit_channel(t,adc,selection,scale,frequency,harmonics,epoch):
    shown=adc*scale
    coord=np.floor((t-epoch)*frequency).astype(int)
    train=selection&(coord%5!=3)
    test=selection&~train
    minimum=6+4*harmonics
    if train.sum()<minimum or test.sum()<minimum:
        raise InputError('The scope requires supported sampling on at least five periods and independently held time samples.')
    cadence=np.median(np.diff(t[selection]))
    if cadence<=0 or frequency*harmonics*cadence>.46:
        raise InputError('The actual clock cannot resolve the selected scope harmonics.')
    field=_orthogonal(t,frequency,harmonics,epoch)
    left=field[train]
    draw,_,rank,values=np.linalg.lstsq(left,shown[train],rcond=1e-10)
    if rank!=left.shape[1]:
        raise InputError('The measured scope clock does not independently span sine, cosine and instrument baseline.')
    suited=left@draw
    error=shown[train]-suited
    final=np.linalg.pinv(left.T@left,hermitian=True)*np.var(error,ddof=left.shape[1])
    measured=draw[2:2+harmonics]-1j*draw[2+harmonics:2+2*harmonics]
    observed_error=shown[test]-field[test]@draw
    nearest=float(abs(values[0]/values[-1]))
    return measured,{
        'trained_samples':int(train.sum()),'held_samples':int(test.sum()),'lost_samples':int((~selection).sum()),
        'fundamental_amplitude':float(abs(measured[0])),'fundamental_phase_deg':float(np.degrees(np.angle(measured[0]))),
        'harmonic_amplitudes':abs(measured).tolist(),'order_index':list(range(1,harmonics+1)),
        'fundamental_covariance':final[np.ix_([2,2+harmonics],[2,2+harmonics])].tolist(),
        'training_RMS':float(np.sqrt(np.mean(error**2))),'held_RMS':float(np.sqrt(np.mean(observed_error**2))),
        'physical_rms_harmonic_distortion':float(np.linalg.norm(measured[1:])/max(abs(measured[0]),1e-12)),
        'actual_period_span':float(np.ptp(t[selection])*frequency),
        'median_positive_clock_spacing_s':float(cadence),'sample_matrix_condition':nearest,
        'longest_observed_clock_gap_s':float(np.max(np.diff(t[selection]))),
    }


def scope_fit(archive,harmonics=3):
    source=mapping(archive.manifest.get('scope'),'Original scope acquisition metadata')
    if source.get('clocks_share_epoch') is not True:
        raise InputError('The native raw recorder has no evidence that the two scope clocks share an epoch.')
    frequency=real(source.get('frequency_hz'),'True raw scope frequency',.04,2e7)
    if not any(abs(frequency-band.physical_hz)<max(frequency*1e-8,1e-7) for band in archive.bands):
        raise InputError('This scope frequency lacks a matching phasor acquisition in the native original.')
    n=integral(harmonics,'Scope harmonic count',1,8)
    if 'wave_seconds' not in archive.arrays:
        raise InputError('This original does not have a native waveform capture.')
    time=archive.arrays['wave_seconds']
    code=archive.arrays['wave_adc']
    samples=archive.arrays['wave_support']&(abs(code.astype(np.int32))<archive.recorder.max_code)
    if not samples.any(axis=0).all():
        raise InputError('The scope must have supported real samples on both original clocks.')
    start=float(np.min(time[samples]))
    volts,view=_fit_channel(time[:,0],code[:,0],samples[:,0],archive.recorder.voltage_mv_per_adu,frequency,n,start)
    current,draw=_fit_channel(time[:,1],code[:,1],samples[:,1],archive.recorder.current_ma_per_adu,frequency,n,start)
    if abs(current[0])<max(1e-8,8*draw['held_RMS']):
        raise InputError('The independent waveform current channel cannot qualify a source phasor above its own held noise.')
    ratio=volts[0]/current[0]
    delay=abs(time[0,0]-time[0,1])
    direct=complex_parts(ratio).tolist()
    return {'archive':archive.id,'actual_frequency_hz':frequency,'common_phase_epoch_s':start,
            'first_clock_timestamp_difference_s':float(delay),
            'voltage_scope_mV':view,'current_scope_mA':draw,
            'actual_scope_transfer_ohms':direct,'transfer_relative_phase_deg':float(np.degrees(np.angle(ratio))),
            'temporal_scope':'Harmonics evaluated directly on the separate native clocks with periodic held time windows.',
            'waveforms':trace_raw(archive)}
