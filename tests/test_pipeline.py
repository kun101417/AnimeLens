import hashlib
import io
import json
from pathlib import Path
import numpy as np
import pytest
from PIL import Image
from fastapi.testclient import TestClient
from backend import db
from backend.app import app
from backend.classifier import fit,predict
from backend.search import search
from backend.vision import nms
from scripts.prepare_dataset import prepare,registry_key
from scripts.evaluate import classification_metrics

@pytest.fixture(autouse=True)
def isolate_pause_and_job_guards(tmp_path,monkeypatch):
    from backend import jobs
    monkeypatch.setattr(jobs,'DATA',tmp_path)

@pytest.fixture
def client(tmp_path,monkeypatch):
    from backend.app import catalog_cache
    catalog_cache.update(until=0,rows=[])
    monkeypatch.setattr(db,'DB',tmp_path/'test.sqlite3')
    monkeypatch.setattr(db,'DATA',tmp_path)
    db.initialize()
    db.save('works',{'id':'w1','title':'凉宫春日的忧郁','name_jp':'涼宮ハルヒの憂鬱','year':'2006年','status':'synced','bangumi_id':485})
    db.save('characters',{'id':'48','bangumi_id':48,'name':'涼宮ハルヒ','name_cn':'凉宫春日','aliases':['团长'],
                          'attributes':['棕发','棕瞳','水手服'],'summary':'角色简介','danbooru_tag':'suzumiya_haruhi'})
    db.add_relation('48','w1','主角')
    with TestClient(app) as c:yield c

def test_api_search_details_and_validation(client):
    result=client.get('/api/characters',params={'q':'brown_hair 水手服'}).json()
    assert result['total']==1
    assert result['items'][0]['name_cn']=='凉宫春日'
    detail=client.get('/api/characters/48').json()
    assert detail['works'][0]['role']=='主角'
    assert all(l['url'].startswith('https://') for l in detail['links'])
    assert client.get('/api/characters/absent').status_code==404
    assert client.get('/api/characters?page=0').status_code==422
    assert client.get('/api/characters?q='+'a'*301).status_code==422
    assert client.get('/').status_code==200

def test_upload_rejects_invalid_and_oversized_content(client):
    assert client.post('/api/recognize',files={'file':('bad.png',b'not an image','image/png')}).status_code==415
    assert client.post('/api/recognize',files={'file':('big.jpg',b'0'*(12*1024*1024+1),'image/jpeg')}).status_code==413
    b=io.BytesIO();Image.new('RGB',(32,32)).save(b,format='GIF')
    assert client.post('/api/recognize',files={'file':('bad.jpg',b.getvalue(),'image/jpeg')}).status_code==415

def test_search_negation_and_identity_order():
    rows=[{'id':'1','name':'别的角色','attributes':['黑发','长发'],'work_titles':['凉宫春日的忧郁']},
          {'id':'2','name':'凉宫春日','attributes':['棕发','水手服'],'work_titles':['凉宫春日的忧郁']}]
    assert search(rows,'凉宫春日')[0]['id']=='2'
    assert [r['id'] for r in search(rows,'黑色头发 长发')]==['1']
    assert [r['id'] for r in search(rows,'不要黑发')]==['2']
    assert search(rows,'金发 双马尾')==[]
    assert search(rows,'凉宫春日 黑发')==[]
    assert [r['id'] for r in search(rows,'凉宫春日 棕发')]==['2']

def image_record(folder,name,cid,seed,source=''):
    im=Image.fromarray(np.random.default_rng(seed).integers(0,256,(160,160,3),dtype=np.uint8))
    path=folder/name;im.save(path)
    return {'path':name,'character_id':cid,'original_source':source,
            'sha256':hashlib.file_digest(path.open('rb'),'sha256').hexdigest()}

def test_duplicate_and_original_source_groups_never_cross_splits(tmp_path):
    rows=[image_record(tmp_path,f'{i}.png','a',i,'https://www.pixiv.net/artworks/100' if i in {0,1} else '') for i in range(12)]
    rows.append(dict(rows[0]))
    accepted,rejected,stats=prepare(rows,tmp_path)
    assert len(accepted)==12
    assert any(r['reason']=='Exact duplicate' for r in rejected)
    source=[r for r in accepted if r['original_source']]
    assert len({r['split'] for r in source})==1
    groups={}
    for r in accepted:groups.setdefault(r['group_id'],set()).add(r['split'])
    assert all(len(s)==1 for s in groups.values())
    assert set(stats['splits'])=={'train','val','test'}

def test_conflicting_labels_quarantined(tmp_path):
    a=image_record(tmp_path,'same.png','a',1)
    b=dict(a,character_id='b')
    accepted,rejected,_=prepare([a,b],tmp_path)
    assert not accepted
    assert len(rejected)==2

def test_existing_holdout_stays_held_out_when_dataset_grows(tmp_path):
    original=[image_record(tmp_path,f'{i}.png','a',i) for i in range(12)]
    old,_,_=prepare(original,tmp_path)
    registry={registry_key(r):r['split'] for r in old}
    extra=[image_record(tmp_path,f'new{i}.png','a',100+i) for i in range(8)]
    new,_,_=prepare(original+extra,tmp_path,registry=registry)
    by_path={r['path']:r['split'] for r in new}
    assert all(by_path[r['path']]==r['split'] for r in old)

def test_trainable_neural_head_learns_and_reloads(tmp_path):
    rng=np.random.default_rng(4)
    centers=np.eye(3,12,dtype=np.float32)*5
    y=np.repeat(np.arange(3),18)
    x=centers[y]+rng.normal(0,.15,(54,12)).astype(np.float32)
    train=np.array([i for i in range(54) if i%3!=0]);val=np.array([i for i in range(54) if i%3==0])
    weights,history=fit(x[train],y[train],x[val],y[val],3,epochs=120,hidden=16,lr=.01)
    assert (predict(x[val],weights).argmax(axis=1)==y[val]).mean()>.95
    path=tmp_path/'head.npz';np.savez(path,**weights)
    loaded=dict(np.load(path,allow_pickle=False))
    np.testing.assert_allclose(predict(x[val],loaded),predict(x[val],weights))

def test_metrics_and_nms():
    r=classification_metrics(['a','a','b'],[['a','b'],['b','a'],['b','a']])
    assert r['top1']==pytest.approx(2/3)
    assert r['top5']==1
    boxes=np.array([[0,0,100,100],[1,1,101,101],[200,200,250,250]],dtype=float)
    assert nms(boxes,np.array([.9,.8,.7]))==[0,2]

def test_background_writer_exclusion_and_pause(tmp_path,monkeypatch):
    from backend import jobs
    monkeypatch.setattr(jobs,'DATA',tmp_path)
    jobs.check_pause()
    with jobs.writer_lock('test'):
        with pytest.raises(RuntimeError,match='already running'):
            with jobs.writer_lock('test'):pass
    with jobs.writer_lock('test'):pass
    (tmp_path/'STOP_REQUESTED').write_text('pause')
    with pytest.raises(InterruptedError):jobs.check_pause()

def test_manifest_recovers_only_interrupted_last_line(tmp_path):
    from scripts.collect import read_manifest
    p=tmp_path/'manifest.jsonl';p.write_text('{"id":1}\n{"id":',encoding='utf-8')
    assert read_manifest(p)==[{'id':1}]
    assert p.read_text(encoding='utf-8')=='{"id":1}\n'
    assert p.with_suffix('.interrupted-line.txt').exists()
    p.write_text('{broken}\n{"id":2}\n',encoding='utf-8')
    with pytest.raises(ValueError,match='line 1'):read_manifest(p)

def test_gallery_shortlist_keeps_different_character_candidates(monkeypatch):
    from backend import vision
    query=np.zeros(768,dtype=np.float32);query[0]=1
    cosine=np.asarray([.999]*100+[.95,.9,.85,.8],dtype=np.float32)
    vectors=np.zeros((104,768),dtype=np.float32)
    vectors[:,0]=cosine;vectors[:,1]=np.sqrt(1-cosine**2)
    labels=np.asarray(['a']*100+['b','c','d','e'])
    class Metric:
        def run(self,_,feeds):
            x=feeds['input']
            assert len(x)<=129,'Refinement must stay bounded, not use the whole 200k gallery'
            return [np.linalg.norm(x[:,None]-x[None,:],axis=-1)]
    monkeypatch.setattr(vision,'session',lambda _:Metric())
    result=vision.rank_features(query,vectors,vectors,labels,top_k=5,shortlist=64)
    assert len(result)==5
    assert {r['character_id'] for r in result}=={'a','b','c','d','e'}


def test_interrupted_features_keep_published_windows_mmap(tmp_path,monkeypatch):
    import json
    from backend import artifacts
    from scripts import extract_features as script
    from PIL import Image
    monkeypatch.setattr(artifacts,'DATA',tmp_path)
    monkeypatch.setattr(script,'DATA',tmp_path)
    old=artifacts.new_snapshot('features')
    np.save(old/'vectors.npy',np.ones((1,768),dtype=np.float32))
    artifacts.publish_snapshot('features',old)
    reader=np.load(old/'vectors.npy',mmap_mode='r')
    image=tmp_path/'sample.png';Image.new('RGB',(32,32)).save(image)
    rows=[{'path':'sample.png','sha256':str(i),'crop_box':None,'split':'train','character_id':'a'} for i in range(2)]
    (tmp_path/'splits.jsonl').write_text('\n'.join(json.dumps(r) for r in rows),encoding='utf-8')
    monkeypatch.setattr(script,'extract',lambda batch:np.full((len(batch),768),2,dtype=np.float32))
    calls=[]
    def pause():
        calls.append(1)
        if len(calls)==2:raise InterruptedError('pause')
    monkeypatch.setattr(script,'check_pause',pause)
    with pytest.raises(InterruptedError):script.main(1)
    assert artifacts.snapshot_folder('features')==old
    assert np.all(reader==1)
    monkeypatch.setattr(script,'check_pause',lambda:None)
    script.main(1)
    new=artifacts.snapshot_folder('features')
    assert new!=old and np.all(np.load(new/'vectors.npy')==2)
    assert np.all(reader==1)


def test_gallery_uses_bound_classifier_not_new_unpublished_head(tmp_path,monkeypatch):
    from backend import artifacts,vision,classifier
    monkeypatch.setattr(artifacts,'DATA',tmp_path)
    info={'feature_manifest_sha256':'old','unknown_threshold':.5}
    old=artifacts.publish_classifier({'labels':np.asarray(['a'])},info,[])
    artifacts.publish_classifier({'labels':np.asarray(['new','other'])},dict(info,feature_manifest_sha256='new'),[])
    gallery=vision.Gallery()
    gallery.meta={'characters':1,'feature_manifest_sha256':'old',
                  'classifier_version':artifacts.snapshot_version('classifier',old)}
    gallery.raw=gallery.norm=np.ones((1,768),dtype=np.float32)
    gallery.labels=np.asarray(['a'])
    gallery.by_character={'a':np.asarray([0])}
    monkeypatch.setattr(gallery,'load',lambda:None)
    monkeypatch.setattr(vision,'extract',lambda images:np.ones((len(images),768),dtype=np.float32))
    monkeypatch.setattr(classifier,'predict',lambda features,weights:np.ones((len(features),len(weights['labels']))))
    monkeypatch.setattr(vision,'rank_features',lambda *args:[{'character_id':'a','reference_row':0,'distance':.01}])
    result=gallery.recognize(Image.new('RGB',(32,32)),multi=False,method='classifier')
    assert result['persons'][0]['candidates'][0]['character_id']=='a'


def test_single_class_refinement_avoids_full_sort_and_label_scan(monkeypatch):
    from backend import vision
    query=np.ones(768,dtype=np.float32)
    vectors=np.ones((5000,768),dtype=np.float32)
    class Labels:
        calls=0
        def __getitem__(self,index):
            self.calls+=1
            assert self.calls<=32,'Must not scan every single-class label'
            return 'a'
    labels=Labels()
    class Metric:
        def run(self,_,feeds):
            size=len(feeds['input'])
            assert size<=33
            return [np.zeros((size,size),dtype=np.float32)]
    monkeypatch.setattr(vision,'session',lambda _:Metric())
    def no_sort(*args,**kwargs):raise AssertionError('Full sorting is unnecessary for one-class refinement')
    monkeypatch.setattr(vision.np,'argsort',no_sort)
    result=vision.rank_features(query,vectors,vectors,labels,1,32,single_class=True)
    assert result[0]['character_id']=='a'


def test_manual_collection_cannot_enter_during_pipeline_training(tmp_path,monkeypatch):
    from backend import jobs
    monkeypatch.setattr(jobs,'DATA',tmp_path)
    monkeypatch.delenv('ANIMELENS_PIPELINE_PID',raising=False)
    with jobs.writer_lock('pipeline'):
        with pytest.raises(RuntimeError,match='pipeline'):
            with jobs.collection_lock():pass
        monkeypatch.setenv('ANIMELENS_PIPELINE_PID','test-parent')
        with jobs.collection_lock():
            with pytest.raises(RuntimeError,match='collection'):
                with jobs.collection_lock():pass


def test_streamed_training_statistics_and_rows_match_dense(tmp_path,monkeypatch):
    from scripts import train_gpu
    monkeypatch.setattr(train_gpu,'check_pause',lambda:None)
    rng=np.random.default_rng(12)
    x=rng.normal(size=(59,768)).astype(np.float32)
    path=tmp_path/'vectors.npy';np.save(path,x)
    vectors=np.load(path,mmap_mode='r')
    indices=list(range(0,59,2))
    expected=x[indices]/np.linalg.norm(x[indices],axis=1,keepdims=True)
    mean,std=train_gpu.feature_statistics(vectors,indices,chunk_size=7)
    np.testing.assert_allclose(mean,expected.mean(0),atol=1e-7)
    np.testing.assert_allclose(std,np.maximum(expected.std(0),.01),atol=1e-7)
    dataset=train_gpu.FeatureRows(vectors,indices,[1]*len(indices),mean,std)
    assert dataset.vectors is vectors
    actual,target=dataset[8]
    np.testing.assert_allclose(actual,(expected[8]-mean)/std,atol=1e-6)
    assert target==1


def test_resume_repairs_missing_reports_before_collection(tmp_path,monkeypatch):
    import json
    from scripts import pipeline
    monkeypatch.setattr(pipeline,'DATA',tmp_path)
    folder=tmp_path/'gallery/v1';folder.mkdir(parents=True)
    (folder.parent/'current.json').write_text(json.dumps({'version':'v1'}))
    meta={'version':'v1','feature_manifest_sha256':'abc','threshold_origin':'validation_known_95pct_no_unknown_fpr'}
    (folder/'meta.json').write_text(json.dumps(meta))
    monkeypatch.setattr(pipeline,'snapshot_folder',lambda *args:tmp_path/'classifier')
    calls=[]
    monkeypatch.setattr(pipeline,'run',lambda *args:calls.append(args))
    pipeline.finish_published_evaluation()
    assert calls[:2]==[('evaluate.py','--split','val','--calibrate'),('evaluate.py','--split','test')]
    reports=tmp_path/'reports';reports.mkdir()
    for name in ['gallery_val','gallery_test']:
        (reports/f'{name}.json').write_text(json.dumps({'gallery_version':'v1','feature_manifest_sha256':'abc'}))
    calls.clear();pipeline.finish_published_evaluation()
    assert calls==[]


def test_empty_archive_fields_do_not_consume_the_next_field():
    from scripts.import_archive import chinese_name,wiki_names
    box='{{Infobox Crt\n|简体中文名=\n|别名={\n[中文名|正确名称]\n[英文名|Valid Name]\n}\n|性别=男\n}}'
    assert chinese_name(box)==''
    assert wiki_names(box)==['正确名称','Valid Name']
    assert chinese_name('|中文名=正常名称\n|别名=另一个名')=='正常名称'


def test_copyright_namesake_must_match_character_work():
    from backend.provenance import WorkVerifier
    verifier=WorkVerifier.__new__(WorkVerifier)
    verifier.character_works={'1':{'w1'}}
    verifier.work_names={'w1':{'一骑当千'}}
    verifier.copyright_names={'sangoku_hime':{'三极姬'},'ikkitousen':{'一骑当千'}}
    assert verifier.match('1',['sangoku_hime'])['status']=='needs_review'
    assert verifier.match('1',['ikkitousen'])['status']=='matched'
    assert verifier.match('missing',['ikkitousen'])['status']=='needs_review'


def test_unverified_danbooru_images_are_quarantined(tmp_path):
    row=image_record(tmp_path,'sample.png','a',20)
    row.update(source_site='danbooru',work_verification={'status':'needs_review'})
    accepted,rejected,_=prepare([row],tmp_path)
    assert not accepted and 'Copyright' in rejected[0]['reason']


def test_reference_route_serves_only_bound_images(client,tmp_path,monkeypatch):
    import backend.app as server
    monkeypatch.setattr(server,'DATA',tmp_path)
    version='20261204-120000-1234'
    folder=tmp_path/'gallery'/version;folder.mkdir(parents=True)
    images=tmp_path/'images';images.mkdir()
    Image.new('RGB',(64,64)).save(images/'train.jpg')
    (tmp_path/'private.txt').write_text('not public')
    (folder/'meta.json').write_text('{}')
    (folder/'references.json').write_text(json.dumps([{'path':'images/train.jpg'},{'path':'private.txt'}]))
    result=client.get(f'/api/references/{version}/0')
    assert result.status_code==200 and result.headers['content-type']=='image/jpeg'
    assert client.get(f'/api/references/{version}/1').status_code==404
    assert client.get(f'/api/references/{version}/-1').status_code==404
    assert client.get('/api/references/not-a-version/0').status_code==404
    assert client.get(f'/api/references/{version}/9999').status_code==404


def test_additive_frontend_contract_keeps_legacy_work_list(client):
    legacy=client.get('/api/works').json()
    paged=client.get('/api/works?page=1&limit=1').json()
    assert isinstance(legacy,list) and paged['items']==legacy[:1] and paged['total']==1
    assert 'recognition_available' in client.get('/api/characters/48').json()
    assert client.get('/api/works?page=0').status_code==422
    db.event('test','event')
    assert isinstance(client.get('/api/events').json()[0]['id'],int)


def test_download_workers_do_not_exceed_the_bound(tmp_path,monkeypatch):
    import threading,time
    from scripts import collect
    active=0;peak=0;guard=threading.Lock()
    def fetch(client,url,target):
        nonlocal active,peak
        with guard:active+=1;peak=max(peak,active)
        time.sleep(.01)
        target.write_text(url)
        with guard:active-=1
    monkeypatch.setattr(collect,'download_image',fetch)
    monkeypatch.setattr(collect,'check_pause',lambda:None)
    items=[({'id':i},{},str(i),tmp_path/f'{i}.jpg') for i in range(8)]
    results=list(collect.download_batch(None,items,4))
    assert 1<peak<=4
    assert [item[0]['id'] for item,error in results]==list(range(8))
    assert all(error is None for item,error in results)


def test_close_competing_candidates_are_not_confident_even_for_top_one(monkeypatch):
    from backend import vision
    gallery=vision.Gallery();gallery.meta={'characters':2,'distance_threshold':.2}
    gallery.raw=gallery.norm=np.ones((2,768),dtype=np.float32);gallery.labels=np.asarray(['a','b'])
    monkeypatch.setattr(gallery,'load',lambda:None)
    monkeypatch.setattr(vision,'extract',lambda images:np.ones((1,768),dtype=np.float32))
    def rank(query,raw,norm,labels,top_k):
        assert top_k>=2
        return [{'character_id':'a','distance':.1,'reference_row':0},{'character_id':'b','distance':.105,'reference_row':1}]
    monkeypatch.setattr(vision,'rank_features',rank)
    person=gallery.recognize(Image.new('RGB',(32,32)),multi=False,top_k=1)['persons'][0]
    assert person['unknown'] and person['unknown_reason']=='similar_candidates'
    assert len(person['candidates'])==1


def test_curriculum_visits_different_works_before_exhausting_one_cast():
    from backend.curriculum import character_order
    rows=[{'id':str(i)} for i in [1,2,3,10,11]]
    relations=[('10','a','主角'),('11','a','主角'),('2','a','配角'),('1','b','主角'),('3','c','主角'),('1','c','配角')]
    result=character_order(rows,relations,['a','b','c'])
    assert [r['id'] for r in result]==['10','1','3','11','2']


def test_array_retention_preserves_active_version_and_reference_metadata(tmp_path,monkeypatch):
    from backend import artifacts
    from backend.config import CCIP_MODEL
    monkeypatch.setattr(artifacts,'DATA',tmp_path)
    versions=[]
    for i in range(7):
        version=f'20261205-00000{i}-1234';versions.append(version)
        folder=tmp_path/'gallery'/version;folder.mkdir(parents=True)
        feature=f'versions/20261205-00000{i}-1234567890a{i}'
        f=tmp_path/'features'/feature;f.mkdir(parents=True)
        (folder/'meta.json').write_text(json.dumps({'model':CCIP_MODEL,'version':version,'feature_version':feature}))
        for name in ['raw.npy','norm.npy']:(folder/name).write_bytes(b'generated')
        (folder/'references.json').write_text('[]')
        (f/'vectors.npy').write_bytes(b'generated')
        (f/'meta.json').write_text(json.dumps({'model':CCIP_MODEL}))
        (f/'records.json').write_text('[]')
    (tmp_path/'gallery/current.json').write_text(json.dumps({'version':versions[0]}))
    (tmp_path/'features/current.json').write_text(json.dumps({'version':feature}))
    result=artifacts.prune_generated_arrays(keep=2)
    assert result['arrays_removed']==12
    for i,version in enumerate(versions):
        folder=tmp_path/'gallery'/version
        assert (folder/'raw.npy').exists()==(i in [0,5,6])
        assert (folder/'references.json').exists() and (folder/'meta.json').exists()


def test_trait_phrases_and_literal_titles_remain_distinct():
    rows=[{'id':'a','name':'测试角色','attributes':['蓝发','短发','眼镜','校服'],'work_titles':['白发魔女传']},
          {'id':'b','name':'另一人','attributes':['蓝发','长发'],'work_titles':['别的作品']}]
    assert [r['id'] for r in search(rows,'帮我找一个蓝色短发、戴着眼镜、穿校服的角色')]==['a']
    assert [r['id'] for r in search(rows,'白发魔女传')]==['a']
    assert [r['id'] for r in search(rows,'不要蓝色长发')]==[]


def test_unconfirmed_namesake_never_links_to_its_wrong_canonical_tag():
    row={'id':'1','bangumi_id':1,'name':'黒田美久','danbooru_tag':'hatsune_miku','mapping_work_status':'unconfirmed'}
    links=db.links(row)
    assert not any('hatsune_miku' in item['url'] for item in links)
    assert any('other_names_match' in item['url'] for item in links)


def test_profile_attributes_ignore_test_queries_and_unverified_sources(client):
    from backend.profiles import refresh_profiles
    rows=[{'character_id':'48','split':'train','source_site':'danbooru','work_verification':{'status':'matched'},'tags':['black_hair']} for _ in range(5)]
    rows += [{'character_id':'48','split':'test','source_site':'danbooru','work_verification':{'status':'matched'},'tags':['blue_hair']} for _ in range(20)]
    rows += [{'character_id':'48','split':'train','source_site':'danbooru','work_verification':{'status':'needs_review'},'tags':['red_hair']} for _ in range(20)]
    db.save('characters',{'id':'99','name':'待核对','danbooru_tag':'unconfirmed'})
    result=refresh_profiles(rows)
    assert result=={'profiles_rebuilt':2,'verified_character_ids':1}
    profile=db.get_character('48')
    assert profile['attributes']==['黑发'] and profile['mapping_work_status']=='matched'
    assert profile['attribute_evidence']['images']==5


def test_supervisor_retries_failures_and_respects_pause(tmp_path,monkeypatch):
    from types import SimpleNamespace
    from scripts import run_pipeline
    monkeypatch.setattr(run_pipeline,'DATA',tmp_path)
    monkeypatch.setattr(run_pipeline.time,'sleep',lambda _:None)
    results=iter([1,0]);calls=[]
    def launch(*args,**kwargs):
        calls.append(1);return SimpleNamespace(returncode=next(results))
    monkeypatch.setattr(run_pipeline.subprocess,'run',launch)
    assert run_pipeline.main(['--target-images','200000'])==0 and len(calls)==2
    calls.clear()
    def pause(*args,**kwargs):
        calls.append(1);(tmp_path/'STOP_REQUESTED').write_text('pause')
        return SimpleNamespace(returncode=1)
    monkeypatch.setattr(run_pipeline.subprocess,'run',pause)
    assert run_pipeline.main([])==130 and len(calls)==1
    assert json.loads((tmp_path/'job_status.json').read_text())['state']=='paused'


def test_anilist_disambiguates_works_and_preserves_concurrent_fields(client,monkeypatch):
    import backend.app as server
    from scripts.collect import save_enrichment
    wrong={'id':123,'name':{'native':'涼宮ハルヒ','alternative':[]},'siteUrl':'https://anilist.co/character/123',
           'media':{'nodes':[{'title':{'native':'別の作品'},'isAdult':False}]}}
    monkeypatch.setattr(server.anilist_client,'anilist_candidates',lambda name:[wrong])
    assert client.post('/api/characters/48/anilist').json()['matched'] is False
    stale=db.get_character('48')
    correct=dict(wrong,media={'nodes':[{'title':{'native':'涼宮ハルヒの憂鬱'},'isAdult':False}]})
    def lookup(name):
        db.patch_character('48',{'attributes':['短发'],'external_ids':{'other_source':'preserved'}})
        return [correct]
    monkeypatch.setattr(server.anilist_client,'anilist_candidates',lookup)
    assert client.post('/api/characters/48/anilist').json()['matched'] is True
    assert db.get_character('48')['attributes']==['短发']
    save_enrichment(stale)
    row=db.get_character('48')
    assert row['external_ids']=={'other_source':'preserved','anilist':123}
    assert row['anilist']['id']==123


def test_mutating_stage_cannot_start_inside_another_pipeline(tmp_path,monkeypatch):
    from backend import jobs
    monkeypatch.delenv('ANIMELENS_PIPELINE_PID',raising=False)
    called=[]
    @jobs.locked_stage
    def stage():called.append(True)
    with jobs.writer_lock('pipeline'):
        with pytest.raises(RuntimeError,match='pipeline'):stage()
    assert called==[]
    stage();assert called==[True]
