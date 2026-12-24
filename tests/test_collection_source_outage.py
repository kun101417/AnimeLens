import json
from types import SimpleNamespace

import httpx
import pytest
from backend.source_payload import SourcePayloadError

from scripts import collect


def setup_collection(tmp_path,monkeypatch,posts):
    events=[]
    monkeypatch.setattr(collect,'DATA',tmp_path)
    monkeypatch.setattr(collect,'initialize',lambda:None)
    monkeypatch.setattr(collect,'check_pause',lambda:None)
    monkeypatch.setattr(collect,'all_rows',lambda table:[{'id':'1','name':'first','danbooru_tag':'first'},
                                                       {'id':'2','name':'second','danbooru_tag':'second'}])
    monkeypatch.setattr(collect,'scoped_character_order',lambda rows:rows)
    monkeypatch.setattr(collect,'SourceClient',lambda:SimpleNamespace(posts=posts))
    monkeypatch.setattr(collect,'WorkVerifier',lambda client:SimpleNamespace(match=lambda *args:{'status':'matched'}))
    monkeypatch.setattr(collect,'save_enrichment',lambda row:None)
    monkeypatch.setattr(collect,'event',lambda *args:events.append(args))
    args=SimpleNamespace(work='',retry_unmapped=False,max_characters=None,character_offset=0,
                         per_character=2,max_images=20,max_pages=1,download_workers=1)
    return args,events


def source_http_error(status):
    request=httpx.Request('GET','https://danbooru.donmai.us/posts.json')
    return httpx.HTTPStatusError('source failed',request=request,response=httpx.Response(status,request=request))


@pytest.mark.parametrize('error',[httpx.ConnectTimeout('TLS timeout'),source_http_error(503)])
def test_metadata_outage_aborts_batch_without_advancing_to_second_character(tmp_path,monkeypatch,error):
    calls=[]
    def posts(tag,*args):
        calls.append(tag)
        raise error
    args,events=setup_collection(tmp_path,monkeypatch,posts)
    with pytest.raises(type(error)):collect.collect(args)
    assert calls==['first']
    status=json.loads((tmp_path/'collection_status.json').read_text())
    assert status['state']=='failed' and status['retryable'] and status['failed_character_id']=='1'
    assert status['images']==0 and not (tmp_path/'manifest.jsonl').exists()


@pytest.mark.parametrize('error,abort',[(httpx.ReadTimeout('CDN interrupted'),True),(ValueError('Image exceeds 20 MiB'),False)])
def test_download_transport_failure_stops_batch_but_bad_image_can_be_skipped(tmp_path,monkeypatch,error,abort):
    calls=[]
    def posts(tag,*args):
        calls.append(tag)
        return [{'id':1,'rating':'g','tag_string_character':tag,'tag_string_copyright':'work',
                 'large_file_url':'https://cdn.donmai.us/test.jpg','file_ext':'jpg'}]
    args,events=setup_collection(tmp_path,monkeypatch,posts)
    monkeypatch.setattr(collect,'download_batch',lambda client,items,workers:((item,error) for item in items))
    if abort:
        with pytest.raises(httpx.ReadTimeout):collect.collect(args)
        assert calls==['first']
    else:
        collect.collect(args)
        assert calls==['first','second'] and any(kind=='image_skipped' for kind,_ in events)
    status=json.loads((tmp_path/'collection_status.json').read_text())
    assert status['state']==('failed' if abort else 'finished_pass')
    assert status['images']==0 and not (tmp_path/'manifest.jsonl').exists()


def test_missing_role_resource_is_not_misreported_as_transient_transport_outage(tmp_path,monkeypatch):
    calls=[]
    def posts(tag,*args):
        calls.append(tag)
        raise source_http_error(404)
    args,events=setup_collection(tmp_path,monkeypatch,posts)
    collect.collect(args)
    assert calls==['first','second'] and len(events)==2
    assert json.loads((tmp_path/'collection_status.json').read_text())['state']=='finished_pass'


def test_invalid_metadata_aborts_batch_without_consuming_next_identity(tmp_path,monkeypatch):
    calls=[]
    def posts(tag,*args):
        calls.append(tag)
        raise SourcePayloadError('Invalid JSON from source (HTTP 200)')
    args,events=setup_collection(tmp_path,monkeypatch,posts)
    with pytest.raises(SourcePayloadError):collect.collect(args)
    status=json.loads((tmp_path/'collection_status.json').read_text())
    assert calls==['first'] and status['state']=='failed'
    assert status['retryable'] is False and status['failed_character_id']=='1'


def test_call_with_retry_recovers_transient_error_and_stops_on_nonretryable():
    from backend.source_failures import call_with_retry
    delays=[]; pauses=[]; n=0
    def flaky():
        nonlocal n
        n+=1
        if n<3:raise httpx.ConnectError('EOF occurred in violation of protocol')
        return 'ok'
    assert call_with_retry(flaky,attempts=3,base_delay=0.5,sleep=delays.append,before_retry=lambda:pauses.append(1))=='ok'
    assert n==3 and delays==[0.5,1.0] and len(pauses)==2

    # Non-retryable error fails immediately without sleeping
    delays.clear(); calls=0
    def bad():
        nonlocal calls; calls+=1; raise ValueError('bad image')
    with pytest.raises(ValueError):call_with_retry(bad,attempts=3,base_delay=0.5,sleep=delays.append)
    assert calls==1 and delays==[]

    # InterruptedError is never retried
    calls=0
    def paused():
        nonlocal calls; calls+=1; raise InterruptedError('pause')
    with pytest.raises(InterruptedError):call_with_retry(paused,attempts=3,base_delay=0.5,sleep=delays.append)
    assert calls==1

    # Exhausting attempts re-raises the original transient error
    calls=0
    def always_down():
        nonlocal calls; calls+=1; raise httpx.ConnectError('still down')
    with pytest.raises(httpx.ConnectError):call_with_retry(always_down,attempts=2,base_delay=0.0,sleep=delays.append)
    assert calls==2


@pytest.mark.parametrize('kwargs',[{'attempts':0},{'attempts':True},{'base_delay':-1},{'base_delay':float('inf')},{'base_delay':True}])
def test_call_with_retry_rejects_invalid_arguments(kwargs):
    from backend.source_failures import call_with_retry
    with pytest.raises(ValueError):call_with_retry(lambda:1,**kwargs)


def test_download_image_retries_transient_tls_error_once_and_saves(tmp_path,monkeypatch):
    import io
    from PIL import Image
    buf=io.BytesIO(); Image.new('RGB',(160,160),(10,20,30)).save(buf,format='JPEG'); raw=buf.getvalue()
    attempts=0
    class FakeResponse:
        is_redirect=False
        def __enter__(self):return self
        def __exit__(self,*args):return False
        def raise_for_status(self):pass
        def iter_bytes(self,size):yield raw
    class FakeHttp:
        def stream(self,method,url,follow_redirects=False):
            nonlocal attempts; attempts+=1
            if attempts==1:raise httpx.ConnectError('[SSL: UNEXPECTED_EOF_WHILE_READING]')
            return FakeResponse()
    monkeypatch.setattr(collect,'check_pause',lambda:None)
    import backend.source_failures as sf
    monkeypatch.setattr(sf.time,'sleep',lambda _:None)
    target=tmp_path/'out.jpg'
    collect.download_image(SimpleNamespace(http=FakeHttp()),'https://cdn.donmai.us/sample.jpg',target)
    assert attempts==2 and target.exists() and target.stat().st_size>0

