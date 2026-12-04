"""HTTP entry points for the local, offline OhmSection workbench."""

from functools import lru_cache
from io import BytesIO
from pathlib import Path
from threading import BoundedSemaphore
import os

from flask import Flask, Response, jsonify, request, send_file
from werkzeug.exceptions import BadRequest, RequestEntityTooLarge

from ohmsection_examples.fixture import KINDS, archive as example_archive

from . import VERSION
from .native import MAX_CAPTURE, stable_json
from .operations import archive_description, catalog, run
from .packet_check import MAX_EVIDENCE, verify_bundle
from .render import annotated_png, artifact_files, report_image, table_bytes
from .storage import Repository
from .units import InputError, mapping


SRC_ROOT=Path(__file__).resolve().parent.parent
TEXT_POLICIES="default-src 'self'; object-src 'none'; script-src 'self'; style-src 'self'; img-src 'self' data: blob:; connect-src 'self'; frame-ancestors 'none'; base-uri 'none'; form-action 'self'"
CALCULATIONS=BoundedSemaphore(2)


@lru_cache(maxsize=8)
def sample_data(name):
    return example_archive(name)


def config_json():
    if request.mimetype!='application/json':
        raise InputError('The calculation settings need a local JSON request.')
    payload=mapping(request.get_json(),'Instrument request')
    if len(stable_json(payload))>24_000:
        raise InputError('The requested operation is larger than the safe settings budget.')
    return payload


def _download(blob,kind,name):
    return send_file(BytesIO(blob),mimetype=kind,download_name=name,as_attachment=True,max_age=0)


def create_app(data_root=None):
    application=Flask('ohmsection',static_folder=SRC_ROOT/'static',static_url_path='/static')
    application.config['MAX_CONTENT_LENGTH']=MAX_EVIDENCE+250_000
    application.config['JSON_SORT_KEYS']=False
    application.json.sort_keys=False
    repository=Repository(data_root or os.environ.get('OHMSECTION_DATA',str(SRC_ROOT/'.data')))
    application.config['repository']=repository

    @application.after_request
    def protect(response):
        response.headers['X-Content-Type-Options']='nosniff'
        response.headers['Content-Security-Policy']=TEXT_POLICIES
        response.headers['Referrer-Policy']='no-referrer'
        if request.path.startswith('/api/') or request.path=='/health':
            response.headers['Cache-Control']='no-store'
        return response

    @application.errorhandler(InputError)
    def physical_error(error):
        return jsonify({'error':str(error),'kind':'physical input or support'}),422

    @application.errorhandler(BadRequest)
    def bad_json(error):
        return jsonify({'error':'The request did not contain correctly encoded instrument settings.'}),400

    @application.errorhandler(RequestEntityTooLarge)
    def big_original(error):
        return jsonify({'error':'The uploaded archive exceeds the local transfer limit.'}),413

    @application.get('/')
    @application.get('/saved/<token>')
    def workbench(token=None):
        return send_file(SRC_ROOT/'static'/'index.html',conditional=True,max_age=0)

    @application.get('/health')
    def health():
        return jsonify({'service':'OhmSection','version':VERSION,'local':True,'status':'healthy'}|repository.minimum_health())

    @application.get('/api/workbench')
    def info():
        demos=[{'name':name,'label':title,'kind':'program-generated independent teaching acquisition'} for name,title in KINDS.items()]
        return jsonify({'product':'OhmSection','version':VERSION,'operations':catalog(),'teaching_examples':demos,
                        'archive_size_limit_bytes':MAX_CAPTURE})

    @application.get('/api/originals')
    def originals():
        return jsonify({'originals':repository.known()})

    @application.post('/api/originals')
    def import_original():
        native=request.files.get('original')
        if native is None or not native.filename:
            raise InputError('Choose a native electrode acquisition ZIP file.')
        raw=native.stream.read(MAX_CAPTURE+1)
        archive,duplicate=repository.ingest(native.filename,raw)
        return jsonify({'original':archive_description(archive),'already_retained':duplicate}),200 if duplicate else 201

    @application.post('/api/examples/<name>')
    def example(name):
        if name not in KINDS:
            raise InputError('Choose a named independent teaching acquisition.')
        archive,duplicate=repository.ingest(name+'.zip',sample_data(name))
        return jsonify({'original':archive_description(archive),'already_retained':duplicate}),200 if duplicate else 201

    @application.get('/api/hall/packages')
    def hall_packages():
        return jsonify({'hall_packages':repository.known_hall()})

    @application.post('/api/hall/packages')
    def import_hall_package():
        upload=request.files.get('package')
        if upload is None or not upload.filename:
            raise InputError('Choose a hall-transfer outer ZIP (pilot-fixture or receipts-C*.zip).')
        raw=upload.stream.read(MAX_CAPTURE+1)
        descriptor=repository.ingest_hall_package(upload.filename,raw)
        return jsonify({'hall_package':descriptor}),200 if descriptor['already_retained'] else 201

    @application.post('/api/hall/evaluate')
    def evaluate_hall():
        upload=request.files.get('package')
        if upload is None or not upload.filename:
            raise InputError('Choose a hall-transfer outer ZIP.')
        raw=upload.stream.read(MAX_CAPTURE+1)
        signed=request.form.get('signed_use') or None
        def compute():
            from .hall_handover import evaluate_bytes
            return evaluate_bytes(raw,upload.filename,signed)
        return under_workload(compute)

    @application.get('/api/originals/<token>')
    def read_original(token):
        return jsonify(archive_description(repository.archive(token)))

    @application.get('/api/originals/<token>/download')
    def download_original(token):
        name,data=repository.original(token)
        return _download(data,'application/zip',name)

    @application.get('/api/results')
    def saved_measurements():
        return jsonify({'saved':repository.all_saved()})

    def under_workload(job):
        if not CALCULATIONS.acquire(blocking=False):
            return jsonify({'error':'Both local calculation slots are occupied. Try the same operation shortly.'}),429
        try:
            value=job()
            return jsonify(value)
        finally:
            CALCULATIONS.release()

    @application.post('/api/calculate')
    def calculate():
        body=config_json()
        return under_workload(lambda:run(repository,body).public)

    @application.get('/api/results/<token>')
    def retained(token):
        return jsonify(repository.measurement(token).public)

    @application.post('/api/results/<token>/save')
    def operator_save(token):
        args=config_json()
        if set(args)-{'name','notes'}:
            raise InputError('Save accepts a workbench label and optional readback notes.')
        return jsonify(repository.saved(token,args.get('name'),args.get('notes','')).public)

    @application.post('/api/results/<token>/recalculate')
    def verify_again(token):
        record=repository.measurement(token)
        if not record.summary['saved']:
            raise InputError('Save the report first to recalculate it from the retained evidence.')
        def compute():
            verified=run(repository,record.summary['calculation'])
            return verified.public|{
                'recalculation':{'original_report_sha256':record.summary['report_sha256'],
                                 'fresh_report_sha256':verified.summary['report_sha256'],
                                 'identical':verified.summary['report_sha256']==record.summary['report_sha256'],
                                 'fresh_original_ids':verified.summary['source_ids']}}
        return under_workload(compute)

    @application.post('/api/evidence/verify')
    def inspect_evidence():
        upload=request.files.get('evidence')
        if upload is None or not upload.filename:
            raise InputError('Choose one previously saved physical evidence ZIP.')
        proof=verify_bundle(upload.stream.read(MAX_EVIDENCE+1))
        if request.form.get('replay')=='true':
            return under_workload(lambda:proof.public|{'recalculation':proof.replay(repository)})
        return jsonify(proof.public)

    @application.get('/api/results/<token>/measurement.json')
    def raw_measurement(token):
        outcome=repository.measurement(token)
        return _download(outcome.report_bytes,'application/json',outcome.summary['id']+'.json')

    @application.get('/api/results/<token>/evidence.zip')
    def evidence(token):
        result=repository.measurement(token)
        component=request.args.get('image')
        artifact={}
        try:
            artifact=artifact_files(result.report,component)
        except InputError:
            if component is not None:
                raise
        return _download(repository.result_package(token,artifact),'application/zip',token+'-evidence.zip')

    @application.get('/api/results/<token>/map.<kind>')
    def image_download(token,kind):
        result=repository.measurement(token)
        view=report_image(result.report,request.args.get('image'))
        if kind=='png':
            return _download(annotated_png(view,citation=token),'image/png',token+'.png')
        if kind=='csv':
            return _download(table_bytes(view),'text/csv; charset=utf-8',token+'.csv')
        raise InputError('Choose PNG or physical coordinate CSV for sheet map export.')

    return application


if __name__=='__main__':
    create_app().run(host='0.0.0.0',port=int(os.environ.get('OHMSECTION_PORT','8080')),debug=False,threaded=True)
