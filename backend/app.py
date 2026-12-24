from contextlib import asynccontextmanager
import io
import json
import warnings
import time
import threading
import re
import hashlib
from collections import defaultdict
from typing import Literal
from fastapi import FastAPI, UploadFile, File, Query, HTTPException, Request
from fastapi.staticfiles import StaticFiles
from fastapi.responses import FileResponse, Response
import httpx
from starlette.concurrency import run_in_threadpool
from PIL import Image, ImageOps, UnidentifiedImageError
from . import db
from .config import DATA, ROOT, MODELS
from .search import search, TAG_ZH
from .vision import gallery, NotReadyError, provider_status,load_references
from .sources import SourceClient, normalize
from .artifacts import snapshot_folder
from .matching import expected_work_names,candidate_matches
from .dataset_goals import dataset_goal_status

@asynccontextmanager
async def lifespan(app):
    db.initialize()
    yield

app=FastAPI(title='AnimeLens 角色识别与检索 API',version='0.1.0',lifespan=lifespan)
app.mount('/static', StaticFiles(directory=ROOT/'frontend'),name='static')
# Only public example thumbnails are served. User uploads stay in memory.
(DATA/'examples').mkdir(exist_ok=True)
(DATA/'avatar_cache').mkdir(exist_ok=True)
app.mount('/examples',StaticFiles(directory=DATA/'examples'),name='examples')
AVATAR_ALLOWED_PREFIXES=('https://api.bgm.tv/','https://lain.bgm.tv/')

def _avatar_url(cid, url):
    if isinstance(url,str) and url.startswith(AVATAR_ALLOWED_PREFIXES):
        return f'/api/avatar/{cid}'
    return url

def _detect_image_mime(data:bytes)->str:
    if data.startswith(b'\x89PNG\r\n\x1a\n'):return 'image/png'
    if data.startswith(b'RIFF') and data[8:12]==b'WEBP':return 'image/webp'
    if data.startswith(b'GIF8'):return 'image/gif'
    return 'image/jpeg'
inference_gate=threading.Semaphore(1)
catalog_cache={'until':0,'rows':[]}
catalog_lock=threading.Lock()
anilist_lock=threading.Lock()
anilist_client=SourceClient()

def catalog_rows():
    with catalog_lock:
        if time.monotonic()<catalog_cache['until']:
            return catalog_cache['rows']
        works={w['id']:w for w in db.all_rows('works')}
        related=defaultdict(list)
        with db.connect() as c:
            for cid,wid,role in c.execute('SELECT character_id,work_id,role FROM relations'):
                w=works.get(wid)
                if w:
                    related[cid].append((0 if role=='主角' else 1, str(w.get('year') or '9999'), w['title']))
        fields=['id','name','name_cn','aliases','attributes','image','danbooru_tag','cv']
        rows=[{key:r.get(key) for key in fields} for r in db.all_rows('characters')]
        for row in rows:
            items=sorted(related[row['id']])
            row['work_titles']=list(dict.fromkeys(t for _,_,t in items))
            row['image']=_avatar_url(row['id'],row.get('image'))
        catalog_cache.update(rows=rows,until=time.monotonic()+15)
        return rows

@app.get('/')
def index():
    return FileResponse(ROOT/'frontend/index.html')

@app.get('/api/status')
def status():
    works=db.all_rows('works')
    with db.connect() as c:
        character_count,mapped_count=c.execute("SELECT COUNT(*),COALESCE(SUM(json_extract(payload,'$.danbooru_tag') IS NOT NULL),0) FROM characters").fetchone()
    images=0
    gallery_chars=0
    try:
        with gallery.lock:
            gallery.load()
            images=len(gallery.labels)
            gallery_chars=gallery.meta['characters']
    except (NotReadyError, OSError, ValueError):
        pass
    collection=DATA/'collection_status.json'
    progress=json.loads(collection.read_text(encoding='utf-8')) if collection.exists() else {}
    progress={**progress,'images':progress.get('images',0),'characters_with_images':progress.get('characters_with_images',0),
              'target_images':progress.get('target_images',200000),'state':progress.get('state','not_started')}
    report_path=DATA/'reports/gallery_test.json'
    report=json.loads(report_path.read_text(encoding='utf-8')) if report_path.exists() else None
    if report and (report.get('feature_manifest_sha256')!=gallery.meta.get('feature_manifest_sha256') or report.get('gallery_version')!=gallery.meta.get('version') or report.get('distance_threshold')!=gallery.meta.get('distance_threshold')):
        report=None
    unknown_path=DATA/'reports/unknown_probe.json'
    unknown=json.loads(unknown_path.read_text(encoding='utf-8')) if unknown_path.exists() else None
    if unknown and (unknown.get('feature_manifest_sha256')!=gallery.meta.get('feature_manifest_sha256') or unknown.get('gallery_version')!=gallery.meta.get('version') or unknown.get('distance_threshold')!=gallery.meta.get('distance_threshold')):
        unknown=None
    if unknown:unknown={key:value for key,value in unknown.items() if key!='results'}
    multi_path=DATA/'reports/multi_probe.json'
    multi=json.loads(multi_path.read_text(encoding='utf-8')) if multi_path.exists() else None
    if multi and (multi.get('feature_manifest_sha256')!=gallery.meta.get('feature_manifest_sha256') or multi.get('gallery_version')!=gallery.meta.get('version') or multi.get('distance_threshold')!=gallery.meta.get('distance_threshold')):
        multi=None
    if multi:multi={key:value for key,value in multi.items() if key!='results'}
    review_path=DATA/'multi_probe/review.json'
    if multi and (not review_path.exists() or multi.get('review_sha256')!=hashlib.file_digest(review_path.open('rb'),'sha256').hexdigest()):
        multi=None
    job_path=DATA/'job_status.json'
    job=json.loads(job_path.read_text(encoding='utf-8')) if job_path.exists() else None
    if job:
        job.setdefault('target_images',200000)
        job.setdefault('target_reached',job.get('images',progress['images'])>=job['target_images'])
    stats_path=DATA/'dataset_stats.json'
    stats=json.loads(stats_path.read_text(encoding='utf-8')) if stats_path.exists() else {}
    data_goals=dataset_goal_status(progress['images'],stats,gallery_chars,
                                  raw_budget=job.get('target_images',200000) if job else progress['target_images'])
    controller_path=DATA/'sample_quality_status.json' if (DATA/'sample_quality_policy.json').exists() else DATA/'dataset_goal_status.json'
    controller=json.loads(controller_path.read_text(encoding='utf-8')) if controller_path.exists() else None
    classifier=snapshot_folder('classifier',gallery.meta.get('classifier_version','legacy'))
    classifier_ready=False
    if (classifier/'head.npz').exists() and (classifier/'meta.json').exists():
        classifier_info=json.loads((classifier/'meta.json').read_text(encoding='utf-8'))
        classifier_ready=bool(images) and classifier_info.get('feature_manifest_sha256')==gallery.meta.get('feature_manifest_sha256')
    return {'works':len(works),'synced_works':sum(w['status']=='synced' for w in works),
        'review_works':sum(w['status']=='needs_review' for w in works),'characters':character_count,
        'mapped_characters':mapped_count,
        'gallery_images':images,'gallery_characters':gallery_chars,'collection':progress,
        'models_ready':all((MODELS/(n+'.onnx')).exists() for n in ['ccip','metric','detector']),
        'target_images':job.get('target_images',200000) if job else progress['target_images'],'inference_provider':'ONNX Runtime / '+', '.join(provider_status()['available']),
        'recognition_ready':images>0,'classifier_ready':classifier_ready,
        'evaluation':report,'unknown_evaluation':unknown,'multi_evaluation':multi,'job':job,'gallery_version':gallery.meta.get('version'),
        'retrieval_index':getattr(gallery,'vector_index',None).backend if getattr(gallery,'vector_index',None) is not None else 'numpy',
        'feature_manifest_sha256':gallery.meta.get('feature_manifest_sha256'),
        'distance_threshold':gallery.meta.get('distance_threshold'),
        'threshold_origin':gallery.meta.get('threshold_origin'),
        'unknown_calibration':gallery.meta.get('unknown_calibration'),
        'data_goals':data_goals,
        'sample_quality':gallery.meta.get('sample_quality'),
        'sample_quality_progress':json.loads((DATA/'reports/sample_quality.json').read_text(encoding='utf-8')) if (DATA/'reports/sample_quality.json').exists() else None,
        'collection_policy':json.loads((DATA/'collection_policy.json').read_text(encoding='utf-8')) if (DATA/'collection_policy.json').exists() else None,
        'goal_controller':controller,
        'scope_url':'https://aaa1111sss.github.io/AnimeSeiDai-Reverse-Engineer/'}

@app.get('/api/characters')
def characters(q:str=Query('',max_length=300),work:str='',attr:str='',recognized:bool=False,page:int=Query(1,ge=1),limit:int=Query(24,ge=1,le=100)):
    result=search(catalog_rows(),q,work,attr)
    indexed=set()
    try:
        with gallery.lock:
            gallery.load();indexed={str(x) for x in gallery.labels}
    except (NotReadyError,OSError,ValueError):pass
    if recognized:result=[r for r in result if r['id'] in indexed]
    start=(page-1)*limit
    items=[dict(r,recognition_available=r['id'] in indexed) for r in result[start:start+limit]]
    return {'items':items,'total':len(result),'page':page,'limit':limit,
            'search_mode':'名称、作品与中英属性标签检索'}

@app.get('/api/avatar/{cid}')
async def character_avatar(cid:str):
    if not re.fullmatch(r'[A-Za-z0-9_-]{1,32}',cid):
        raise HTTPException(400,'无效角色 ID')
    cache_dir=DATA/'avatar_cache'
    cache_dir.mkdir(exist_ok=True)
    cached=cache_dir/f'{cid}.bin'
    headers={'Cache-Control':'public, max-age=2592000'}
    if cached.exists() and cached.stat().st_size>200:
        data=cached.read_bytes()
        return Response(content=data,media_type=_detect_image_mime(data),headers=headers)
    row=db.get_character(cid)
    url=row.get('image') if row else None
    if not isinstance(url,str) or not url.startswith(AVATAR_ALLOWED_PREFIXES):
        raise HTTPException(404,'无可用头像')
    try:
        async with httpx.AsyncClient(follow_redirects=True,timeout=10.0) as client:
            r=await client.get(url,headers={'User-Agent':'AnimeLens/1.0 (+https://github.com/animelens)'})
        ctype=(r.headers.get('content-type') or '').split(';')[0].strip().lower()
        if r.status_code!=200 or len(r.content)<=200 or not ctype.startswith('image/'):
            raise HTTPException(404,'头像加载失败')
        tmp=cache_dir/f'{cid}.{threading.get_ident()}.tmp'
        tmp.write_bytes(r.content)
        tmp.replace(cached)
        return Response(content=r.content,media_type=ctype,headers=headers)
    except HTTPException:
        raise
    except Exception:
        raise HTTPException(502,'头像源暂时不可用')

@app.get('/api/characters/{cid}')
def character(cid:str):
    row=db.get_character(cid)
    if row is None:
        raise HTTPException(404,'角色不存在')
    row['image']=_avatar_url(cid,row.get('image'))
    indexed=False
    published_count=None
    published_quality=None
    published_version=None
    try:
        with gallery.lock:
            gallery.load()
            indexed=str(cid) in gallery.by_character
            published_count=len(gallery.by_character.get(str(cid), ()))
            published_quality=gallery.meta.get('sample_quality')
            published_version=gallery.meta.get('version')
    except (NotReadyError,OSError,ValueError):pass
    from .quality_support import read_character_support
    recent=read_character_support(DATA/'reports/sample_quality.csv',str(cid))
    support=None
    if recent is not None or published_quality is not None:
        support={'recent_cleaned':recent,'published_train_references':published_count,
                 'gallery_version':published_version,
                 'min_train_groups':published_quality.get('min_train_groups') if published_quality else None,
                 'target_train_groups':published_quality.get('target_train_groups') if published_quality else None}
    return dict(row,links=db.links(row),recognition_available=indexed,sample_quality_support=support)

@app.get('/api/works')
def works(q:str='',status:str='',page:int|None=Query(None,ge=1),limit:int=Query(50,ge=1,le=800)):
    rows=[w for w in db.all_rows('works') if q.lower() in w['title'].lower() and (not status or w['status']==status)]
    if page is None:return rows
    start=(page-1)*limit
    return {'items':rows[start:start+limit],'total':len(rows),'page':page,'limit':limit}

@app.get('/api/references/{version}/{row}')
def reference_image(version:str,row:int):
    if not re.fullmatch(r'\d{8}-\d{6}-\d+',version) or row<0:raise HTTPException(404,'参考图不存在')
    folder=DATA/'gallery'/version
    try:
        meta=json.loads((folder/'meta.json').read_text(encoding='utf-8'))
        references=load_references(folder,meta)
        if row>=len(references):raise HTTPException(404,'参考图不存在')
        path=(DATA/references[row]['path']).resolve()
        if not path.is_relative_to((DATA/'images').resolve()) or not path.is_file():raise HTTPException(404,'参考图不存在')
    except (OSError,ValueError,KeyError,TypeError):raise HTTPException(404,'参考图不存在')
    return FileResponse(path,media_type='image/jpeg',headers={'Cache-Control':'private, max-age=86400'})

@app.post('/api/characters/{cid}/anilist')
def lookup_anilist(cid:str):
    row=db.get_character(cid)
    if row is None:raise HTTPException(404,'角色不存在')
    work_names=expected_work_names(row)
    if row.get('anilist') and candidate_matches(row,row['anilist'],work_names):
        return {'matched':True,'character':row['anilist'],'cached':True}
    if row.get('anilist'):
        db.patch_character(cid,{'anilist':None,'external_ids':{'anilist':None}})
    try:
        with anilist_lock:
            candidates=anilist_client.anilist_candidates(row['name'])
        matches=[c for c in candidates if candidate_matches(row,c,work_names)]
        if len(matches)!=1:
            return {'matched':False,'candidates':[{'id':c['id'],'name':c['name'],'url':c['siteUrl']} for c in candidates]}
        item=matches[0]
        item['media']['nodes']=[m for m in item['media']['nodes'] if not m.get('isAdult')]
        db.patch_character(cid,{'external_ids':{'anilist':item['id']},'anilist':item,
                               'anilist_match_evidence':'exact_character_name_and_franchise'})
        return {'matched':True,'character':item,'cached':False}
    except (ValueError, OSError, RuntimeError) as e:
        raise HTTPException(502,'AniList 暂不可用，可使用角色详情中的外部搜索入口')
    except Exception:
        raise HTTPException(502,'AniList 查询失败，请稍后重试')

@app.get('/api/attributes')
def attributes():
    return list(dict.fromkeys(TAG_ZH.values()))

@app.get('/api/examples')
def examples():
    path=DATA/'examples/index.json'
    return json.loads(path.read_text(encoding='utf-8')) if path.exists() else []

@app.post('/api/recognize')
async def recognize(file:UploadFile=File(...),multi:bool=True,top_k:int=Query(5,ge=1,le=10),method:Literal['gallery','classifier']='gallery'):
    data=await file.read(12*1024*1024+1)
    await file.close()
    if len(data)>12*1024*1024:
        raise HTTPException(413,'图片不能超过 12 MB')
    try:
        with warnings.catch_warnings():
            warnings.simplefilter('error',Image.DecompressionBombWarning)
            image=Image.open(io.BytesIO(data))
            if image.width*image.height>24_000_000:
                raise HTTPException(413,'图片不能超过 2400 万像素')
            if image.format not in {'PNG','JPEG','WEBP'}:
                raise HTTPException(415,'请上传 JPG、PNG 或 WebP 图片')
            image=ImageOps.exif_transpose(image).convert('RGB')
            image.load()
    except (UnidentifiedImageError,OSError,Image.DecompressionBombError,Image.DecompressionBombWarning):
        raise HTTPException(415,'无法读取图片，请换一张 JPG、PNG 或 WebP 图片')
    if not inference_gate.acquire(blocking=False):
        raise HTTPException(429,'正在处理另一张图片，请稍后重试')
    started=time.perf_counter()
    try:
        result=await run_in_threadpool(gallery.recognize,image,multi,top_k,method)
        for person in result['persons']:
            for candidate in person['candidates']:
                ch=db.get_character(candidate['character_id'])
                if ch:
                    ch['image']=_avatar_url(ch['id'],ch.get('image'))
                candidate['character']=ch
        return dict(result,elapsed_ms=round((time.perf_counter()-started)*1000),image_size=list(image.size))
    except NotReadyError as e:
        raise HTTPException(409,str(e))
    except Exception:
        db.event('inference_error','模型推理失败；请查看服务器日志')
        import logging
        logging.exception('Inference failed')
        raise HTTPException(503,'模型推理失败，请检查本地模型与索引文件')
    finally:
        inference_gate.release()

@app.get('/api/events')
def events():
    with db.connect() as c:
        return [{'id':i,'kind':k,'message':m,'created_at':t} for i,k,m,t in c.execute(
            'SELECT id,kind,message,created_at FROM events ORDER BY id DESC LIMIT 30')]
