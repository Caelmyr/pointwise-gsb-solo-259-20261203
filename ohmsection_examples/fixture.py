"""Teaching observations from separate noise, surveyed geometry and passive boundary physics."""
import numpy as np
from scipy.spatial import Delaunay

from ohmsection.fem import ElectrodeModel, channels, complex_parts
from ohmsection.native import build
from ohmsection.topology import Chamber


KINDS={
    'working-sheet':'Working sheet · two buried inclusions',
    'blank-reference':'Certified blank · separate acquisition',
    'independent-return':'Return bench · independently reseated sheet',
    'changed-sheet':'Return bench · changed sheet',
    'contact-change':'Certified blank · dry contact E06',
    'survey-shift':'Working sheet · translated survey datum',
    'thin-contact':'Working sheet · weak right-side contacts',
}
R=9
F=(237.,593.,1217.,2231.)
E=16
N=E*3
SIG=.72
BETA=.036
MAX=32767
VS=.000022
IS=.000061
VN=.00024
IN=.000065
TS=1.6e-8


def surveyed_mesh(shift=None):
    rng=np.random.default_rng(3524)
    angles=2*np.pi*np.arange(N)/N
    outer=np.column_stack((np.cos(angles),np.sin(angles)))
    axes=np.linspace(-.952,.952,16)
    inside=np.array([(x,y) for x in axes for y in axes if np.hypot(x,y)<.95])
    inside+=rng.normal(0,.0019,inside.shape)
    outline=(np.concatenate((outer,inside))*54)@np.array([[1.,.027],[.003,.918]])
    cells=Delaunay(outline).simplices
    edges=np.array([(k,(k+1)%N,j) for j in range(E) for k in (3*j,3*j+1)],np.int32)
    return outline+([0.,0.] if shift is None else shift),cells.astype(np.int32),edges


def schedule():
    adjacent=[(i,(i+1)%E) for i in range(E)]
    held=[(0,8),(2,10),(6,14),(4,12)]
    audit=[(1,9),(3,11)]
    result=[]
    for i,(a,b) in enumerate(adjacent+held+audit):
        receive=[]
        for offset in (0,2,4,6,8,10,12,14):
            pair=((a+offset)%E,(a+offset+1)%E)
            if not set(pair)&{a,b} or offset==0:
                receive.append(pair)
        for pair in held+audit:
            if not set(pair)&{a,b} and tuple(sorted(pair)) not in {tuple(sorted(one)) for one in receive}:
                receive.append(pair)
        role='training' if i<E else 'held' if i<E+len(held) else 'audit'
        result.append({'id':role+'-'+str(i+1).zfill(2),'drive_kind':'bipolar','drive_contacts':[a,b],
                       'nominal_ma':.78,'role':role,'receive_pairs':receive})
    return result


def _truth(kind,centers,frequency):
    x,y=centers.T
    if kind=='survey-shift':
        x=x-3.6
        y=y+2.2
    gamma=np.full(len(x),SIG+1j*BETA*frequency/1000.,complex)
    if kind in ('blank-reference','contact-change'):
        return gamma
    region_a=((x+15)/22)**2+((y-10)/15)**2<=1
    region_b=((x-22)/15)**2+((y+14)/19)**2<=1
    gamma[region_a]+=.41+1j*.025*frequency/1000
    gamma[region_b]+=-.24+1j*.13*frequency/1000
    if kind=='changed-sheet':
        gamma[((x-14)/12)**2+((y-16)/9)**2<=1]+=.31+1j*.02*frequency/1000
    return gamma


def _codes(x,scale):
    return np.clip(np.rint(complex_parts(x)/scale),-MAX,MAX).astype(np.int16)


def _contact(freq,kind,rng):
    terminal=np.arange(E)
    z=.026*(1+.23*np.sin(terminal*.77))+1j*.0025*(freq/1000)*(1+.18*np.cos(terminal*.69))
    if kind in ('contact-change','independent-return','thin-contact'):
        z[5]=.053+1j*.0068*freq/1000
    z+=rng.normal(0,.00015,E)+1j*rng.normal(0,.000075,E)
    estimate=z+rng.normal(0,.00013,E)+1j*rng.normal(0,.00008,E)
    return z,complex_parts(estimate)


def _scope(frequency,rng):
    n=1400
    clock_i=np.arange(n)/19842+rng.normal(0,7e-8,n)
    clock_v=.000019+np.arange(n)/19132+rng.normal(0,1.2e-7,n)
    i=.75*np.cos(2*np.pi*frequency*clock_i+.21)+.001*np.cos(4*np.pi*frequency*clock_i)
    v=.027*np.cos(2*np.pi*frequency*clock_v-.25)+.00022*np.sin(6*np.pi*frequency*clock_v)
    voltage=np.rint((v+rng.normal(0,VN,n))/VS)
    current=np.rint((i+rng.normal(0,IN,n))/IS)
    raw=np.column_stack((voltage,current)).clip(-MAX,MAX).astype(np.int16)
    support=np.ones(raw.shape,bool)
    support[140:173,0]=False
    support[890:898,1]=False
    return np.column_stack((clock_v,clock_i)),raw,support


def _markers(chamber,rng):
    height,width=152,188
    y,x=np.meshgrid(np.linspace(-55,55,height),np.linspace(-61,61,width),indexing='ij')
    result=np.round(180+rng.normal(0,15,(height,width)))
    for i,(mx,my) in enumerate(chamber.terminal_center):
        result+=(430+40*(i%3))*np.exp(-((x-mx)**2+(y-my)**2)/2.8)
    return result.clip(0,65535).astype(np.uint16),(abs(x)<59.5)&(abs(y)<53.5),chamber.terminal_center+rng.normal(0,.09,(E,2))


def archive(kind):
    index=list(KINDS).index(kind)
    seed=14067+index*406
    rng=np.random.default_rng(seed)
    shift=(3.6,-2.2) if kind=='survey-shift' else None
    vertices,cells,edges=surveyed_mesh(shift)
    chamber=Chamber.create(vertices,cells,edges,E)
    model=ElectrodeModel(chamber)
    acquisitions=schedule()
    drive=channels(E,[item['drive_contacts'] for item in acquisitions])
    shape=(len(F),len(drive),R)
    codes_v=np.zeros((*shape,E,2),np.int16)
    codes_i=np.zeros_like(codes_v)
    support_v=np.ones((*shape,E),bool)
    support_i=np.ones_like(support_v)
    contacts=np.zeros((len(F),E,2))
    contact_support=np.ones((len(F),E),bool)
    contact_sigma=np.full((len(F),E),.00018)
    base=100.+float(seed%213)+np.arange(np.prod(shape)).reshape(shape)*.014
    clocks=np.stack((base+rng.normal(.000011,.00000033,shape),base),axis=-1)
    visit=430+index
    for band,frequency in enumerate(F):
        impedance,contacts[band]=_contact(frequency,kind,rng)
        response=model.create(_truth(kind,chamber.centers,frequency),impedance).terminal(drive)
        operator=(.78+rng.normal(0,.020,shape[1:]))*np.exp(1j*rng.normal(.14,.07,shape[1:]))
        timing=clocks[band,:,:,0]-clocks[band,:,:,1]
        read=operator[...,None]*response[:,None,:]*np.exp(2j*np.pi*frequency*timing)[...,None]
        read+=rng.normal(0,VN,read.shape)+1j*rng.normal(0,VN,read.shape)
        leads=operator[...,None]*drive[:,None,:]
        leads+=rng.normal(0,IN,leads.shape)+1j*rng.normal(0,IN,leads.shape)
        codes_v[band]=_codes(read,VS)
        codes_i[band]=_codes(leads,IS)
        support_v[band,1,2,5]=False
        support_v[band,8,3,2]=False
        support_i[band,6,2,6]=False
        codes_v[band,0,7,4,1]=MAX
        if kind=='thin-contact':
            contact_support[band,11:14]=False
    times,traces,trace_mask=_scope(F[0],rng)
    marker,marker_support,pts=_markers(chamber,rng)
    return build({
        'title':KINDS[kind],
        'origin':'Program-generated inert sheet measurements. Independent visits use separate electrical noise, contact readings, clocks and survey marker raster.',
        'sheet_role':'certified_contact_calibration' if kind in ('blank-reference','contact-change') else 'working_sheet',
        'kind':'Synthetic inert electrical sheet','visit':f'visit-{visit}','specimen':'reference-strip' if kind in ('blank-reference','contact-change') else 'serial-os-117',
        'datum':'offset-resurvey' if kind=='survey-shift' else 'chamber-lip-a',
        'bands':[{'id':f'eb-{int(freq)}','actual_hz':freq,'held':idx==3} for idx,freq in enumerate(F)],
        'sources':acquisitions,'electrodes':[f'E{i+1:02}' for i in range(E)],'repetitions':R,
        'recorder':{'id':f'os-recorder-{visit}','max_code':MAX,'voltage_mv_per_adu':VS,
                    'current_ma_per_adu':IS,'voltage_noise_mv':VN,'current_noise_ma':IN,'clock_uncertainty_s':TS},
        'certified_blank':{'sheet_sigma_s':SIG,'imaginary_at_1khz_s':BETA,'sheet_thickness_mm':1.9,
                           'basis':'Independently measured four-wire calibration coupon at the nominal bath temperature.'},
        'scope':{'frequency_hz':F[0],'clocks_share_epoch':True},
        'survey_preview_mm':{'extent_mm':[[-61,-55],[61,55]],'first_row':'minimum y'},
    },{
        'vertices_mm':vertices,'triangles':cells,'boundary_edges':edges,
        'voltage_iq':codes_v,'current_iq':codes_i,'voltage_support':support_v,'current_support':support_i,'clocks_s':clocks,
        'contact_iq':contacts,'contact_support':contact_support,'contact_sigma':contact_sigma,
        'wave_seconds':times,'wave_adc':traces,'wave_support':trace_mask,
        'marker_adc':marker,'marker_support':marker_support,'marker_location_mm':pts,
    })
