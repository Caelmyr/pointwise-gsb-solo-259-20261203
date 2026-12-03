"""Read independent boundary-voltage and current observations in exact native order."""

from dataclasses import dataclass
from hashlib import sha256
from io import BytesIO
from math import prod
import json
from zipfile import BadZipFile, ZIP_DEFLATED, ZipFile, ZipInfo

import numpy as np
from numpy.lib import format as np_format

from .units import (InputError, checked, choose, integral, key, mapping, real, rows, text, unique)


SCHEMA='ohmsection-electrode-archive/1'
MAX_CAPTURE=28*1024**2
MAX_INFLATED=54*1024**2
MAX_NUMERIC_ITEMS=6_000_000
MIN_VERTICES=18
MAX_VERTICES=1800
MAX_TRIANGLES=3600
VE=1e-3
MI=1e-3
PARTS={
    'vertices_mm','triangles','boundary_edges','voltage_iq','current_iq','voltage_support','current_support',
    'clocks_s','contact_iq','contact_support','contact_sigma','wave_seconds','wave_adc','wave_support',
    'marker_adc','marker_support','marker_location_mm','branch_shunt_iq','branch_support'
}
REQUIRED={'vertices_mm','triangles','boundary_edges','voltage_iq','current_iq','voltage_support',
          'current_support','clocks_s','contact_iq','contact_support','contact_sigma'}


def digest(value):
    return sha256(value).hexdigest()


def stable_json(value):
    try:
        return json.dumps(value,ensure_ascii=False,sort_keys=True,separators=(',',':'),allow_nan=False).encode()
    except (TypeError,ValueError) as error:
        raise InputError('Physical report values must use finite JSON numbers and ordinary units.') from error


def _no_duplicate(items):
    root={}
    for a,b in items:
        if a in root:
            raise InputError('The source manifest contains a duplicate field.')
        root[a]=b
    return root


def _reject_json_constant(value):
    raise InputError(f'The manifest uses the nonfinite constant {value}.')


def read_json(raw,label,size=460_000):
    if len(raw)>size:
        raise InputError(f'{label} exceeds the integrity reading limit.')
    try:
        return json.loads(raw.decode(),object_pairs_hook=_no_duplicate,parse_constant=_reject_json_constant)
    except (UnicodeError,json.JSONDecodeError) as error:
        raise InputError(f'{label} requires a JSON document encoded as UTF-8.') from error


def npy_bytes(value):
    output=BytesIO()
    np.save(output,np.asarray(value),allow_pickle=False)
    return output.getvalue()


def pack(members):
    buffer=BytesIO()
    with ZipFile(buffer,'w',ZIP_DEFLATED,compresslevel=5) as archive:
        for name,payload in members.items():
            entry=ZipInfo(name,(2025,1,1,0,0,0))
            entry.compress_type=ZIP_DEFLATED
            entry.external_attr=0o100644<<16
            archive.writestr(entry,payload,compresslevel=5)
    return buffer.getvalue()


def _header(buffer,version):
    if version==(1,0):
        return np_format.read_array_header_1_0(buffer,max_header_size=2300)
    if version==(2,0):
        return np_format.read_array_header_2_0(buffer,max_header_size=2300)
    raise InputError('Native arrays require the NumPy 1 or 2 file header.')


def load_array(payload,name,kind,shape=None,max_cells=MAX_NUMERIC_ITEMS):
    try:
        buffer=BytesIO(payload)
        actual,fortran,dtype=_header(buffer,np_format.read_magic(buffer))
        destination=buffer.tell()
        if fortran or dtype.kind not in kind or dtype.hasobject:
            raise InputError(f'{name} must use the declared numeric type and C storage order.')
        if shape is not None and tuple(shape)!=actual:
            raise InputError(f'{name} shape must be {tuple(shape)}.')
        if not 1<=len(actual)<=6 or any(n<1 for n in actual) or prod(actual)>max_cells:
            raise InputError(f'{name} exceeds the maximum decoded array size.')
        if len(payload)-destination!=prod(actual)*dtype.itemsize:
            raise InputError(f'{name} bytes do not match the array shape.')
        value=np.frombuffer(payload,dtype=dtype,offset=destination).reshape(actual)
        if dtype.kind=='f' and not np.isfinite(value).all():
            raise InputError(f'{name} includes a nonfinite actual observation.')
        value.setflags(write=False)
        return value
    except (ValueError,TypeError,EOFError) as error:
        if isinstance(error,InputError):
            raise
        raise InputError(f'{name} requires a numeric original array.') from error


def _mask(payload,name,shape):
    answer=load_array(payload,name,'bu',shape)
    if answer.dtype.itemsize!=1 or np.any(answer>1):
        raise InputError(f'{name} needs byte or Boolean 0/1 original support.')
    return answer.astype(bool,copy=False)


def _declared_sha(value):
    if not isinstance(value,str) or len(value)!=64 or any(v not in '0123456789abcdef' for v in value):
        raise InputError('Each physical original must declare one SHA-256 digest.')
    return value


def _read_packet(raw):
    if not 0<len(raw)<=MAX_CAPTURE:
        raise InputError('Choose an exact native ZIP up to 28 MiB.')
    try:
        with ZipFile(BytesIO(raw)) as archive:
            members=archive.infolist()
            names=[entry.filename for entry in members]
            if len(names)!=len(set(names)) or len(names)>22 or sum(row.file_size for row in members)>MAX_INFLATED:
                raise InputError('Duplicate members or excessive decoded source size.')
            if set(names)-{'observation.json'}-{f'original/{name}.npy' for name in PARTS} or 'observation.json' not in names:
                raise InputError('The native package contains unsupported or undeclared members.')
            header=mapping(read_json(archive.read('observation.json'),'observation.json'),'Observation manifest')
            if header.get('format')!=SCHEMA:
                raise InputError(f'Choose the native format {SCHEMA}.')
            described=mapping(header.get('sha256_by_member'),'Declared native hashes')
            if set(names)-{'observation.json'}!={f'original/{k}.npy' for k in described} or not REQUIRED<=set(described):
                raise InputError('The ZIP does not match the required physical original declarations.')
            files={}
            for name,checksum in described.items():
                backing=archive.read(f'original/{name}.npy')
                if digest(backing)!=_declared_sha(checksum):
                    raise InputError(f'Native {name} bytes do not match their declared checksum.')
                files[name]=backing
            return header,files
    except (BadZipFile,RuntimeError,NotImplementedError,KeyError) as error:
        raise InputError('The native acquisition ZIP could not be decoded and verified.') from error


@dataclass(frozen=True)
class Recorder:
    id: str
    max_code: int
    voltage_mv_per_adu: float
    current_ma_per_adu: float
    voltage_noise_mv: float
    current_noise_ma: float
    reference_sigma_s: float
    shunt_ohms: float | None

    @classmethod
    def read(cls,value):
        raw=mapping(value,'Native recorder calibration')
        shunt=raw.get('independent_branch_shunt_ohms')
        return cls(key(raw.get('id'),'Recorder identity'),integral(raw.get('max_code'),'Symmetric ADC limit',256,32767),
            real(raw.get('voltage_mv_per_adu'),'Voltage mV per native ADC code',1e-7,500.),
            real(raw.get('current_ma_per_adu'),'Current mA per native ADC code',1e-8,40.),
            real(raw.get('voltage_noise_mv'),'Independent voltage observation noise in mV',1e-6,50.),
            real(raw.get('current_noise_ma'),'Independent current sensor noise mA',1e-8,20.),
            real(raw.get('clock_uncertainty_s'),'Shared clock uncertainty in seconds',1e-9,2.),
            None if shunt is None else real(shunt,'Separate measured witness branch shunt in ohms',1e-6,100.))

    def public(self):
        return {'id':self.id,'max_code':self.max_code,'voltage_mv_per_adu':self.voltage_mv_per_adu,
                'current_ma_per_adu':self.current_ma_per_adu,'voltage_noise_mv':self.voltage_noise_mv,'current_noise_ma':self.current_noise_ma,
                'clock_uncertainty_s':self.reference_sigma_s,'independent_branch_shunt_ohms':self.shunt_ohms}


@dataclass(frozen=True)
class Band:
    id: str
    physical_hz: float
    held: bool

    @classmethod
    def read(cls,value):
        raw=mapping(value,'Measured acquisition band')
        return cls(key(raw.get('id'),'Frequency label'),real(raw.get('actual_hz'),'Actual source frequency',.04,2e7),
                   checked(raw.get('held',False),'Leave this separate physical frequency out of fitting'))

    def public(self):
        return {'id':self.id,'actual_hz':self.physical_hz,'held':self.held}


@dataclass(frozen=True)
class Injection:
    id: str
    kind: str
    drive_contacts: tuple
    nominal_ma: float
    use: str
    receive: tuple

    @classmethod
    def read(cls,value,electrodes):
        item=mapping(value,'Recorded excitation')
        label=key(item.get('id'),'Original current excitation ID')
        style=choose(item.get('drive_kind'),'Source kind',('bipolar','distributed'))
        minimum=2 if style=='bipolar' else 3
        maximum=2 if style=='bipolar' else len(electrodes)
        offered=rows(item.get('drive_contacts'),'Actual connected source electrodes',minimum,maximum)
        drawn=tuple(integral(i,'Original drive electrode',0,len(electrodes)-1) for i in offered)
        unique(drawn,'Source electrodes')
        current=real(item.get('nominal_ma'),'Declared physical excitation magnitude in mA',.001,50)
        role=choose(item.get('role'),'Original excitation evidence role',('training','held','audit'))
        candidates=rows(item.get('receive_pairs'),'Documented original voltage pickup pairs',2,250)
        result=tuple(_pair(row,len(electrodes)) for row in candidates)
        unique([tuple(sorted(pair)) for pair in result],'Pickup pairs')
        return cls(label,style,drawn,current,role,result)

    def public(self):
        return {'id':self.id,'drive_kind':self.kind,'drive_contacts':list(self.drive_contacts),'nominal_ma':self.nominal_ma,
                'role':self.use,'receive_pairs':[list(row) for row in self.receive]}


def _pair(value,amount):
    a,b=rows(value,'Original positive and negative sense electrodes',2,2)
    a=integral(a,'Positive original pickup',0,amount-1)
    b=integral(b,'Negative original pickup',0,amount-1)
    if a==b:
        raise InputError('A voltage differential requires two distinct electrodes.')
    return a,b


@dataclass(frozen=True)
class Reference:
    sigma_s: float
    reactive_s_at_1khz: float
    slab_thickness_mm: float
    description: str

    @classmethod
    def read(cls,value):
        row=mapping(value,'Independently certified sheet reference')
        return cls(real(row.get('sheet_sigma_s'),'Certified conductivity in siemens per square',1e-7,1e4),
                   real(row.get('imaginary_at_1khz_s',0.),'Certified sheet susceptance at 1 kHz',0,1e4),
                   real(row.get('sheet_thickness_mm'),'True measured thickness in mm',.001,500.),
                   text(row.get('basis'),'Independent reference description',250))

    def gamma(self,frequency):
        return self.sigma_s+1j*self.reactive_s_at_1khz*frequency/1000.

    def public(self):
        return {'sheet_sigma_s':self.sigma_s,'imaginary_at_1khz_s':self.reactive_s_at_1khz,
                'sheet_thickness_mm':self.slab_thickness_mm,'basis':self.description}


@dataclass(frozen=True)
class PhysicalArchive:
    sha256: str
    title: str
    origin: str
    kind: str
    visit: str
    specimen: str
    datum: str
    bands: tuple
    drives: tuple
    electrodes: tuple
    repetitions: int
    recorder: Recorder
    reference: Reference
    arrays: dict
    manifest: dict

    @property
    def id(self):
        return 'electrodes-'+self.sha256[:24]

    @property
    def shape(self):
        return (len(self.bands),len(self.drives),self.repetitions,len(self.electrodes))

    @property
    def geometry_hash(self):
        fields=('vertices_mm','triangles','boundary_edges')
        return digest(b''.join(npy_bytes(self.arrays[key]) for key in fields))

    def band(self,label):
        if label is None:
            label=self.bands[0].id
        label=key(label,'Physical frequency selection')
        for i,item in enumerate(self.bands):
            if item.id==label:
                return i,item
        raise InputError('That actual frequency was not captured.')

    def shot(self,label):
        if label is None:
            label=self.drives[0].id
        label=key(label,'Current source selection')
        for i,item in enumerate(self.drives):
            if item.id==label:
                return i,item
        raise InputError('That current source was not captured.')

    def public(self):
        return {'id':self.id,'sha256':self.sha256,'title':self.title,'kind':self.kind,'origin':self.origin,'visit':self.visit,
                'specimen':self.specimen,'datum':self.datum,'frequencies':[one.public() for one in self.bands],
                'sources':[one.public() for one in self.drives],'electrodes':list(self.electrodes),'shape':list(self.shape),
                'recorder':self.recorder.public(),'blank_reference':self.reference.public(),'geometry_sha256':self.geometry_hash,
                'native_voltage_support_count':int(self.arrays['voltage_support'].sum()),
                'native_current_support_count':int(self.arrays['current_support'].sum()),
                'meshed_physical_vertices':int(len(self.arrays['vertices_mm'])),'physical_triangles':int(len(self.arrays['triangles'])),
                'has_original_time_trace':'wave_adc' in self.arrays,
                'has_separately_logged_branch_recorder':'branch_shunt_iq' in self.arrays}


def _mesh(parts,size):
    vertices=load_array(parts['vertices_mm'],'Signed measured coordinate pairs','f',max_cells=MAX_VERTICES*2)
    if vertices.ndim!=2 or vertices.shape[1]!=2 or not MIN_VERTICES<=len(vertices)<=MAX_VERTICES or np.max(abs(vertices))>1e5:
        raise InputError('The native geometry requires 18–1800 independently declared xy geometry vertices in millimetres.')
    cells=load_array(parts['triangles'],'Original geometry triangles','ui',max_cells=MAX_TRIANGLES*3)
    if cells.ndim!=2 or cells.shape[1]!=3 or len(cells)<16 or np.any(cells<0) or np.max(cells)>=len(vertices):
        raise InputError('Each triangle must refer to three existing physical vertices.')
    ends=load_array(parts['boundary_edges'],'Native physical electrode contacts','ui',max_cells=MAX_VERTICES*3)
    if ends.ndim!=2 or ends.shape[1]!=3 or len(ends)<size or np.any(ends<0):
        raise InputError('Every electrode needs at least one real mesh contact edge.')
    if np.max(ends[:,:2])>=len(vertices) or np.max(ends[:,2])>=size:
        raise InputError('One actual electrode contact segment points outside the declared physical geometry.')
    return {'vertices_mm':vertices,'triangles':cells,'boundary_edges':ends}


def _original_codes(parts,figure,recorder,name):
    data=load_array(parts[name],name,'i',(*figure,2))
    if data.dtype.itemsize!=2 or np.max(data)>recorder.max_code or np.min(data)<-recorder.max_code:
        raise InputError(f'{name} must be original signed 16-bit I and Q within ADC limits.')
    return data


def _electrical(parts,figure,recorder):
    frequency,shots,r,e=figure
    data={'voltage_iq':_original_codes(parts,figure,recorder,'voltage_iq'),
          'current_iq':_original_codes(parts,figure,recorder,'current_iq')}
    for name in ('voltage_support','current_support'):
        data[name]=_mask(parts[name],name,figure)
    clock=load_array(parts['clocks_s'],'Actual independent voltage and current clocks','f',(frequency,shots,r,2))
    if np.any(clock<0) or np.max(clock)>1e8 or np.any(np.diff(clock,axis=2)<=0):
        raise InputError('Current and pickup clocks must each increase through actually ordered repeat shots.')
    across=load_array(parts['contact_iq'],'Independent contact impedance in ohm mm','f',(frequency,e,2))
    uncertainty=load_array(parts['contact_sigma'],'Independent physical contact standard error','f',(frequency,e))
    allowed=_mask(parts['contact_support'],'Contact impedance original support',(frequency,e))
    if np.any(allowed & ((across[...,0]<=1e-5)|(across[...,0]>1e6)|(np.abs(across[...,1])>1e6)|(uncertainty<=0)|(uncertainty>10000.))):
        raise InputError('Supported passive contact impedances need positive real part and finite independent uncertainty.')
    return data|{'clocks_s':clock,'contact_iq':across,'contact_sigma':uncertainty,'contact_support':allowed}


def _extra_waveforms(parts,arrays,frequency):
    names=('wave_seconds','wave_adc','wave_support')
    if not any(one in parts for one in names):
        return
    if not all(one in parts for one in names):
        raise InputError('A native raw time run needs its two true time records, scope waveform and support.')
    times=load_array(parts['wave_seconds'],'Raw time capture clock','f',max_cells=40000)
    if times.ndim!=2 or times.shape[1]!=2 or not 32<=len(times)<=20000 or not np.all(np.diff(times,axis=0)>0):
        raise InputError('Independently acquired current and voltage oscilloscope clocks must increase.')
    raw=load_array(parts['wave_adc'],'Native raw oscilloscope ADC','i',(len(times),2))
    mask=_mask(parts['wave_support'],'Physical raw scope support',raw.shape)
    arrays|={'wave_seconds':times,'wave_adc':raw,'wave_support':mask}


def _extra_sources(parts,arrays,figure,recorder):
    names=('marker_adc','marker_support','marker_location_mm')
    if any(one in parts for one in names):
        if not all(one in parts for one in names):
            raise InputError('Original station marks need actual ADC, independent support and physical mark coordinates.')
        marks=load_array(parts['marker_adc'],'Native edge evidence raster','ui',max_cells=2_400_000)
        if marks.ndim!=2 or min(marks.shape)<16:
            raise InputError('The terminal credit raster requires a native two-dimensional original.')
        support=_mask(parts['marker_support'],'Independent station raster support',marks.shape)
        coords=load_array(parts['marker_location_mm'],'Actual surveyed terminal mark centers','f',(figure[-1],2))
        arrays|={'marker_adc':marks,'marker_support':support,'marker_location_mm':coords}
    has='branch_shunt_iq' in parts or 'branch_support' in parts
    if has:
        if not all(one in parts for one in ('branch_shunt_iq','branch_support')) or recorder.shunt_ohms is None:
            raise InputError('Separate branch readings require an actual measured four-wire shunt and original support.')
        branch=load_array(parts['branch_shunt_iq'],'Independent branch source phasor ADC','i',(*figure[:3],2))
        if branch.dtype.itemsize!=2 or np.max(abs(branch.astype(np.int32)))>recorder.max_code:
            raise InputError('The independent branch uses the same declared signed ADC endpoints.')
        arrays|={'branch_shunt_iq':branch,'branch_support':_mask(parts['branch_support'],'Independent branch supports',figure[:3])}


def parse(raw):
    meta,parts=_read_packet(raw)
    electrode=tuple(key(row,'Native electrode label') for row in rows(meta.get('electrodes'),'Actual electrode identities',8,34))
    unique(electrode,'Electrode labels')
    bands=tuple(Band.read(row) for row in rows(meta.get('bands'),'Physical acquired frequencies',1,10))
    unique([one.id for one in bands],'Physical frequency identifiers')
    if any(a.physical_hz>=b.physical_hz for a,b in zip(bands[:-1],bands[1:])):
        raise InputError('Native acquired frequencies must be listed in physical ascending order.')
    shots=tuple(Injection.read(row,electrode) for row in rows(meta.get('sources'),'True excitations',4,72))
    unique([one.id for one in shots],'Original excitation IDs')
    repeat=integral(meta.get('repetitions'),'Physically repeated ADC blocks',1,40)
    recorder=Recorder.read(meta.get('recorder'))
    reference=Reference.read(meta.get('certified_blank'))
    size=(len(bands),len(shots),repeat,len(electrode))
    arrays=_mesh(parts,len(electrode))|_electrical(parts,size,recorder)
    _extra_waveforms(parts,arrays,bands)
    _extra_sources(parts,arrays,size,recorder)
    return PhysicalArchive(digest(raw),text(meta.get('title'),'Original title'),text(meta.get('origin'),'Acquisition provenance',650),
                           choose(meta.get('kind'),'Acquisition origin',('Synthetic inert electrical sheet','Independent instrument observation')),
                           key(meta.get('visit'),'Independent visit ID'),key(meta.get('specimen'),'Physical specimen ID'),
                           key(meta.get('datum'),'Native physical survey datum'),bands,shots,electrode,repeat,recorder,reference,arrays,meta)


def build(header,arrays):
    members={name:npy_bytes(x) for name,x in arrays.items()}
    if not REQUIRED<=set(members)<=PARTS:
        raise InputError('Provide known acquisition parts and all required physical arrays.')
    document=dict(header)|{'format':SCHEMA,'sha256_by_member':{key:digest(value) for key,value in members.items()}}
    output=pack({'observation.json':stable_json(document),**{f'original/{k}.npy':v for k,v in members.items()}})
    parse(output)
    return output
