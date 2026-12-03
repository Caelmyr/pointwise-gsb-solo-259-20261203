"""Offline reading and replay of an evidence bundle from another workbench."""

from dataclasses import dataclass
from io import BytesIO
from zipfile import BadZipFile, ZipFile

import numpy as np
from PIL import Image, UnidentifiedImageError

from .native import MAX_CAPTURE, digest, load_array, parse, read_json, stable_json
from .operations import Request, run
from .storage import result_id, source_id
from .topology import Chamber
from .units import InputError, mapping, rows


MAX_EVIDENCE=74*1024**2
MAX_EXPANDED=122*1024**2
NORMAL_MEMBERS=('evidence.json','measurement.json')
DERIVED_NAMES={
    'derived/physical-map.png','derived/physical-map.csv','derived/spatial-metadata.json',
    'derived/support.npy','derived/values.npy','derived/survey-x-mm.npy','derived/survey-y-mm.npy',
}


def _digest_line(value,label):
    if not isinstance(value,str) or len(value)!=64 or any(symbol not in '0123456789abcdef' for symbol in value):
        raise InputError(f'{label} does not have a complete evidence digest.')
    return value


def _open_member(archive,path,maximum):
    if path not in archive.namelist():
        raise InputError('The evidence file is missing an original or derived member it declares.')
    entry=archive.getinfo(path)
    if not 0<entry.file_size<=maximum:
        raise InputError('The evidence file contains an empty or oversized measured member.')
    return archive.read(entry)


def _open_payload(raw):
    if not 0<len(raw)<=MAX_EVIDENCE:
        raise InputError('The evidence bundle must be a ZIP up to 74 MiB.')
    try:
        container=ZipFile(BytesIO(raw))
    except BadZipFile as error:
        raise InputError('The evidence bundle is not an independently readable ZIP.') from error
    listing=container.infolist()
    names=[entry.filename for entry in listing]
    if len(names)!=len(set(names)) or len(listing)>18 or sum(item.file_size for item in listing)>MAX_EXPANDED:
        container.close()
        raise InputError('The evidence file repeats physical members or expands beyond its evidence limit.')
    return container


@dataclass(frozen=True)
class PacketSource:
    id: str
    filename: str
    raw: bytes
    archive: object

    @classmethod
    def read(cls,scope,no,item):
        one=mapping(item,'Evidence original entry')
        token=source_id(one.get('archive_id'))
        expected=f'originals/{no+1}-{token}.zip'
        if one.get('embedded_path')!=expected:
            raise InputError('An evidence original is not at its declared native member path.')
        payload=_open_member(scope,expected,MAX_CAPTURE)
        original=parse(payload)
        Chamber.from_archive(original)
        if original.sha256!=_digest_line(one.get('sha256'),'Actual original') or original.id!=token:
            raise InputError('An embedded physical original disagrees with its exact evidence record.')
        return cls(token,one.get('original_filename'),payload,original)

    def public(self):
        return {'archive_id':self.id,'sha256':self.archive.sha256,'original_filename':self.filename,
                'physical_title':self.archive.title,'measured_visit':self.archive.visit,
                'actual_recording_basis':self.archive.kind,'geometry_sha256':self.archive.geometry_hash}


@dataclass(frozen=True)
class Bundle:
    packet_digest: str
    record: dict
    report: dict
    originals: tuple
    map_evidence: dict | None

    @property
    def public(self):
        return {'bundle_sha256':self.packet_digest,'immutable_record':self.record,
                'independently_verified_originals':[one.public() for one in self.originals],
                'exact_spatial_export':self.map_evidence,
                'qualification':'Evidence digests, physical acquisition identities and spatial export support verified.'}

    def replay(self,repository):
        for source in self.originals:
            stored,_=repository.ingest(source.filename,source.raw)
            if stored.id!=source.id:
                raise InputError('The imported physical original was assigned an unexpected identity.')
        measured=run(repository,self.record['calculation'])
        exact=measured.summary['report_sha256']==self.record['report_sha256']
        return {'recorded_digest':self.record['report_sha256'],'recalculated_digest':measured.summary['report_sha256'],
                'reported_calculation_identical':exact,'independent_replay_record':measured.summary,
                'source_ids':measured.summary['source_ids'],'replay_uses_original_bytes':True}


def _read_map(payloads):
    metadata=read_json(payloads['derived/spatial-metadata.json'],'Physical map metadata')
    values=load_array(payloads['derived/values.npy'],'Exported physical scalar values','f')
    support=load_array(payloads['derived/support.npy'],'Exported physical support mask','b',values.shape)
    x=load_array(payloads['derived/survey-x-mm.npy'],'Exported calibration x positions','f')
    y=load_array(payloads['derived/survey-y-mm.npy'],'Exported calibration y positions','f')
    if values.ndim!=2 or (len(y),len(x))!=values.shape or not support.any() or x.ndim!=1 or y.ndim!=1:
        raise InputError('The evidence image has inconsistent measured dimensions or no physical support.')
    if (np.diff(x)<=0).any() or (np.diff(y)<=0).any():
        raise InputError('Evidence image axis positions must ascend with the stored numeric values.')
    ordinary=mapping(metadata,'Evidence map axis metadata')
    if ordinary.get('pixel_center_x_mm')!=x.tolist() or ordinary.get('pixel_center_y_mm')!=y.tolist():
        raise InputError('Evidence image coordinates do not match their exact stored numerical axes.')
    if int(support.sum())!=ordinary.get('measured_pixel_count'):
        raise InputError('Evidence image support count differs from its metadata.')
    try:
        with Image.open(BytesIO(payloads['derived/physical-map.png'])) as pixels:
            if pixels.format!='PNG' or pixels.size!=(840,724):
                raise InputError('The measured visualization does not match its expected annotated export.')
            meta=read_json(pixels.info.get('ohmsection_image_record','').encode(),'PNG physical metadata')
            if meta!=ordinary:
                raise InputError('Annotated PNG metadata does not match the physical measurement coordinate record.')
            pixels.verify()
    except (UnidentifiedImageError,OSError,ValueError) as error:
        raise InputError('The embedded measured PNG could not be verified.') from error
    return {'quantity':ordinary.get('physical_quantity'),'unit':ordinary.get('units'),
            'actual_shape':list(values.shape),'measured_pixels':int(support.sum()),
            'valid_range':[float(values[support].min()),float(values[support].max())],
            'scope_verified':True}


def verify_bundle(raw):
    with _open_payload(raw) as scope:
        manifest=mapping(read_json(_open_member(scope,'evidence.json',450_000),'Evidence manifest'),
                         'Verified physical evidence manifest')
        if manifest.get('format')!='ohmsection-measurement-evidence/1' or manifest.get('derived_report_member')!='measurement.json':
            raise InputError('Choose an exact OhmSection measurement evidence ZIP.')
        record=mapping(manifest.get('immutable_measurement'),'Stored calculated measurement identity')
        calculation=Request.read(record.get('calculation'))
        token=result_id(record.get('id'))
        detail=_open_member(scope,'measurement.json',16*1024**2)
        wanted=_digest_line(record.get('report_sha256'),'Stored report')
        contents=read_json(detail,'Calculated measure report',16*1024**2)
        if digest(detail)!=wanted:
            raise InputError('The embedded calculation does not match its stored evidence digest.')
        expected='section-'+digest(b'\n'.join((stable_json(record['calculation']),wanted.encode())))[:32]
        if expected!=token or calculation.tool.id!=record.get('mode') or contents.get('method_id')!=calculation.tool.id:
            raise InputError('Evidence identity does not bind this report to the recorded physical operation.')
        sources_now=tuple(PacketSource.read(scope,no,source) for no,source in enumerate(
            rows(manifest.get('sources'),'Originals retained with the measurement',1,2)))
        identifies=tuple(data.id for data in sources_now)
        if identifies!=tuple(record.get('source_ids',[])) or identifies!=tuple(i for i in (calculation.primary,calculation.secondary) if i):
            raise InputError('The physical original identities do not match the recorded calculation request.')
        directory={f'originals/{i+1}-{source.id}.zip' for i,source in enumerate(sources_now)}
        raw_derived=mapping(manifest.get('derived_file_digests'),'Declared generated map products')
        if raw_derived and set(raw_derived)!=DERIVED_NAMES:
            raise InputError('The generated map evidence must preserve values, support, both coordinate arrays and spatial metadata.')
        if set(scope.namelist())!=set(NORMAL_MEMBERS)|directory|set(raw_derived):
            raise InputError('The bundle contains additional or absent native measurement evidence members.')
        payloads={}
        for name,value in raw_derived.items():
            binary=_open_member(scope,name,17*1024**2)
            if digest(binary)!=_digest_line(value,name):
                raise InputError('A derived raster or its mask did not travel with its exact evidence digest.')
            payloads[name]=binary
        map_evidence=_read_map(payloads) if payloads else None
    return Bundle(digest(raw),record,contents,sources_now,map_evidence)
