"""Atomic original retention, immutable derived measures and explicit operator saves."""

from contextlib import contextmanager
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
import json
import re
import sqlite3
import zlib

from .native import digest, pack, parse, stable_json
from .units import InputError, key, text


SCHEMA_VERSION=1
RESULT_PATTERN=re.compile(r'^section-[a-f0-9]{32}$')
ORIGINAL_PATTERN=re.compile(r'^electrodes-[a-f0-9]{24}$')
COLLECTION_LIMIT=220
RESULT_BYTE_LIMIT=16*1024**2
COMPRESSED_LIMIT=14*1024**2
DATABASE_SCHEMA="""
CREATE TABLE IF NOT EXISTS acquisitions(
  id TEXT PRIMARY KEY, sha TEXT NOT NULL UNIQUE, filename TEXT NOT NULL,
  source BLOB NOT NULL, registered_at TEXT NOT NULL,
  title TEXT NOT NULL, specimen TEXT NOT NULL, visit TEXT NOT NULL, basis TEXT NOT NULL);
CREATE TABLE IF NOT EXISTS results(
  id TEXT PRIMARY KEY, operation TEXT NOT NULL,
  source_a TEXT NOT NULL REFERENCES acquisitions(id),
  source_b TEXT REFERENCES acquisitions(id),
  settings BLOB NOT NULL, report BLOB NOT NULL, report_sha TEXT NOT NULL,
  run_at TEXT NOT NULL);
CREATE TABLE IF NOT EXISTS saved_results(
  id TEXT PRIMARY KEY REFERENCES results(id),
  display_label TEXT NOT NULL, analyst_notes TEXT NOT NULL, saved_at TEXT NOT NULL);
CREATE TABLE IF NOT EXISTS hall_packages(
  sha TEXT PRIMARY KEY, filename TEXT NOT NULL, source BLOB NOT NULL,
  registered_at TEXT NOT NULL, notice TEXT NOT NULL, inner_ids TEXT NOT NULL);
CREATE INDEX IF NOT EXISTS by_acquisition_visit ON acquisitions(specimen,visit,id);
CREATE INDEX IF NOT EXISTS by_source_result ON results(source_a,operation,id);
CREATE INDEX IF NOT EXISTS by_hall_registered ON hall_packages(registered_at DESC,sha);
"""


def now():
    return datetime.now(timezone.utc).isoformat(timespec='seconds').replace('+00:00','Z')


def source_id(value):
    if not isinstance(value,str) or not ORIGINAL_PATTERN.fullmatch(value):
        raise InputError('Choose a retained native acquisition by its actual archive identity.')
    return value


def result_id(value):
    if not isinstance(value,str) or not RESULT_PATTERN.fullmatch(value):
        raise InputError('Choose a retained physical measurement by its actual result identity.')
    return value


def basename(raw):
    filename=Path(str(raw).replace('\\','/')).name
    filename=''.join(c for c in filename if c.isalnum() or c in '- _.').strip('. ')
    if not filename:
        filename='physical-original.zip'
    if not filename.lower().endswith('.zip'):
        filename+='.zip'
    if len(filename)>120:
        filename=filename[:116]+'.zip'
    return filename


def _literal(blob):
    return json.loads(bytes(blob).decode())


def _inflate(blob,expected):
    stream=zlib.decompressobj()
    parts=stream.decompress(blob,RESULT_BYTE_LIMIT+1)
    if len(parts)>RESULT_BYTE_LIMIT or not stream.eof or stream.unconsumed_tail or stream.unused_data or digest(parts)!=expected:
        raise InputError('The stored measured result did not match its immutable evidence checksum.')
    return parts


@dataclass(frozen=True)
class Saved:
    summary: dict
    report: dict
    report_bytes: bytes

    @property
    def public(self):
        return {'record':self.summary,'report':self.report}


class Repository:
    def __init__(self,root):
        path=Path(root)
        path.mkdir(parents=True,exist_ok=True)
        self.db=path/'electrode_measurements.sqlite3'
        with self.open() as conn:
            conn.execute('PRAGMA journal_mode=WAL')
            version=conn.execute('PRAGMA user_version').fetchone()[0]
            if version not in (0,SCHEMA_VERSION):
                raise InputError('The stored acquisition volume has a newer unknown schema.')
            conn.executescript(DATABASE_SCHEMA)
            conn.execute(f'PRAGMA user_version={SCHEMA_VERSION}')

    @contextmanager
    def open(self):
        conn=sqlite3.connect(self.db,timeout=25,isolation_level='DEFERRED')
        conn.row_factory=sqlite3.Row
        conn.execute('PRAGMA foreign_keys=ON')
        try:
            yield conn
        finally:
            conn.close()

    def known(self):
        with self.open() as conn:
            result=conn.execute('SELECT id,sha,filename,registered_at,title,specimen,visit,basis FROM acquisitions '
                                'ORDER BY registered_at DESC,id LIMIT ?',(COLLECTION_LIMIT,)).fetchall()
            return [dict(row) for row in result]

    def ingest(self,filename,raw):
        archive=parse(raw)
        from .topology import Chamber
        Chamber.from_archive(archive)
        with self.open() as conn:
            with conn:
                result=conn.execute('INSERT INTO acquisitions(id,sha,filename,source,registered_at,title,specimen,visit,basis) '
                                    'VALUES(?,?,?,?,?,?,?,?,?) ON CONFLICT(id) DO NOTHING',
                                    (archive.id,archive.sha256,basename(filename),sqlite3.Binary(raw),now(),archive.title,
                                     archive.specimen,archive.visit,archive.kind))
                duplicate=result.rowcount==0
                original=conn.execute('SELECT sha FROM acquisitions WHERE id=?',(archive.id,)).fetchone()
                if original is None or original['sha']!=archive.sha256:
                    raise InputError('The exact stored original did not match this acquisition identity.')
        return archive,duplicate

    def ingest_hall_package(self,filename,raw):
        """Retain an outer hall-transfer ZIP and ingest its inner native packages."""
        from .hall_handover import MOUNTS, load_hall_bytes
        safe_name=basename(filename)
        pkg=load_hall_bytes(raw,safe_name)
        with self.open() as conn:
            with conn:
                existing=conn.execute('SELECT sha FROM hall_packages WHERE sha=?',(pkg.sha256,)).fetchone()
                duplicate=existing is not None
                if not duplicate:
                    conn.execute('INSERT INTO hall_packages(sha,filename,source,registered_at,notice,inner_ids) '
                                 'VALUES(?,?,?,?,?,?)',
                                 (pkg.sha256,safe_name,sqlite3.Binary(raw),now(),
                                  stable_json(pkg.notice).decode(),'{}'))
        inner_ids={}
        for mount in MOUNTS:
            for polarity in ('positive','negative'):
                member=f'{mount}/{polarity}.zip'
                inner_raw=pkg.files[member]
                archive,already=self.ingest(f'{mount}-{polarity}.zip',inner_raw)
                inner_ids[member]={'archive_id':archive.id,'sha256':archive.sha256,
                                   'embedded_path':member,'already_retained':already}
        encoded=stable_json(inner_ids).decode()
        with self.open() as conn:
            with conn:
                conn.execute('UPDATE hall_packages SET inner_ids=? WHERE sha=?',(encoded,pkg.sha256))
        anchor=inner_ids.get('installed/positive.zip') or inner_ids.get('low/positive.zip')
        return {'hall_sha256':pkg.sha256,'filename':safe_name,'already_retained':duplicate,
                'notice':pkg.notice,'inner':inner_ids,'anchor_primary':anchor['archive_id']}

    def known_hall(self):
        with self.open() as conn:
            rows=conn.execute('SELECT sha,filename,registered_at,notice,inner_ids FROM hall_packages '
                              'ORDER BY registered_at DESC,sha LIMIT ?',(COLLECTION_LIMIT,)).fetchall()
        result=[]
        for row in rows:
            inner=json.loads(row['inner_ids'] or '{}')
            anchor=(inner.get('installed/positive.zip') or inner.get('low/positive.zip') or {}).get('archive_id')
            result.append({'hall_sha256':row['sha'],'filename':row['filename'],
                           'registered_at':row['registered_at'],'notice':json.loads(row['notice']),
                           'inner':inner,'anchor_primary':anchor})
        return result

    def hall_package(self,sha):
        if not isinstance(sha,str) or not re.fullmatch(r'[0-9a-f]{64}',sha):
            raise InputError('Choose a retained hall-transfer package by its exact SHA-256 identity.')
        with self.open() as conn:
            row=conn.execute('SELECT filename,source FROM hall_packages WHERE sha=?',(sha,)).fetchone()
            if row is None:
                raise InputError('The required hall-transfer package is unavailable in this volume.')
            raw=bytes(row['source'])
        if digest(raw)!=sha:
            raise InputError('The retained hall-transfer package failed its exact checksum.')
        return row['filename'],raw

    def original(self,token):
        token=source_id(token)
        with self.open() as conn:
            result=conn.execute('SELECT sha,filename,source FROM acquisitions WHERE id=?',(token,)).fetchone()
            if result is None:
                raise InputError('The required physical original is unavailable in this volume.')
            raw=bytes(result['source'])
        if digest(raw)!=result['sha']:
            raise InputError('The retained physical original failed its exact checksum.')
        return result['filename'],raw

    def archive(self,token):
        _,raw=self.original(token)
        return parse(raw)

    def minimum_health(self):
        with self.open() as conn:
            schema=conn.execute('PRAGMA user_version').fetchone()[0]
            active=conn.execute('SELECT COUNT(*) FROM acquisitions').fetchone()[0]
            trials=conn.execute('SELECT COUNT(*) FROM saved_results').fetchone()[0]
        return {'storage_schema':int(schema),'retained_originals':int(active),'saved_results':int(trials)}

    def calculated(self,request,report):
        clean=stable_json(request)
        exact=stable_json(report)
        if len(exact)>RESULT_BYTE_LIMIT:
            raise InputError('The computed report is too large to preserve. Narrow the physical source or raster range.')
        compressed=zlib.compress(exact,6)
        if len(compressed)>COMPRESSED_LIMIT:
            raise InputError('The safely encoded physical report exceeds the stored evidence capacity.')
        value=digest(exact)
        label='section-'+digest(b'\n'.join((clean,value.encode())))[:32]
        with self.open() as conn:
            with conn:
                conn.execute('INSERT INTO results(id,operation,source_a,source_b,settings,report,report_sha,run_at) '
                             'VALUES(?,?,?,?,?,?,?,?) ON CONFLICT(id) DO NOTHING',
                             (label,request['operation'],request['primary'],request.get('secondary'),clean,compressed,value,now()))
        return self.measurement(label)

    def measurement(self,token):
        with self.open() as conn:
            detail=conn.execute('SELECT results.*, saved_results.display_label, saved_results.analyst_notes, saved_results.saved_at '
                                'FROM results LEFT JOIN saved_results ON results.id=saved_results.id WHERE results.id=?',
                                (result_id(token),)).fetchone()
            if detail is None:
                raise InputError('This computed physical result is unavailable.')
        data=_inflate(detail['report'],detail['report_sha'])
        meta={'id':detail['id'],'report_sha256':detail['report_sha'],'mode':detail['operation'],
              'source_ids':[value for value in (detail['source_a'],detail['source_b']) if value],
              'calculation':_literal(detail['settings']),'calculated_at':detail['run_at'],
              'saved':detail['saved_at'] is not None,'saved_at':detail['saved_at'],
              'display_label':detail['display_label'],'analyst_notes':detail['analyst_notes']}
        return Saved(meta,_literal(data),data)

    def saved(self,token,name,notes=''):
        label=text(name,'Result name',110)
        if not isinstance(notes,str) or len(notes)>1800 or any(ord(i)<32 and i not in '\n\t' for i in notes):
            raise InputError('Operator notes can hold up to 1800 ordinary text characters.')
        result=result_id(token)
        checked=self.measurement(result)
        with self.open() as conn:
            with conn:
                conn.execute('INSERT INTO saved_results VALUES(?,?,?,?) ON CONFLICT(id) DO UPDATE SET '
                             'display_label=excluded.display_label,analyst_notes=excluded.analyst_notes',
                             (result,label,notes,now()))
        return self.measurement(checked.summary['id'])

    def all_saved(self,limit=120):
        with self.open() as conn:
            values=conn.execute('SELECT r.id, r.operation, r.source_a, r.source_b, r.report_sha, '
                                's.display_label, s.analyst_notes, s.saved_at FROM results r '
                                'JOIN saved_results s ON r.id=s.id ORDER BY s.saved_at DESC,r.id LIMIT ?',(limit,)).fetchall()
        return [dict(row) for row in values]

    def result_package(self,token,artifact_members=None):
        retained=self.measurement(token)
        if not retained.summary['saved']:
            raise InputError('Save the physical report before packaging its immutable original evidence.')
        report=retained.summary
        members={}
        sources=[]
        for i,value in enumerate(report['source_ids']):
            filename,raw=self.original(value)
            arcname=f'originals/{i+1}-{value}.zip'
            members[arcname]=raw
            sources.append({'archive_id':value,'original_filename':filename,'embedded_path':arcname,'sha256':digest(raw)})
        exports={} if artifact_members is None else artifact_members
        member_evidence={title:digest(data) for title,data in exports.items()}
        manifest={'format':'ohmsection-measurement-evidence/1','immutable_measurement':report,
                  'sources':sources,'derived_report_member':'measurement.json','derived_file_digests':member_evidence,
                  'recalculation':'Open the retained measurement and recalculate from its original archive identifiers and settings.'}
        return pack({'evidence.json':stable_json(manifest),
                     'measurement.json':retained.report_bytes,**members,**exports})
