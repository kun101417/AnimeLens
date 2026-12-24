import httpx
import pytest

from backend import sources
from backend.source_payload import SourcePayloadError


@pytest.fixture
def source_client(tmp_path,monkeypatch):
    monkeypatch.setattr(sources,'DATA',tmp_path)
    monkeypatch.setattr(sources.time,'sleep',lambda seconds:None)
    clients=[]
    def make(handler):
        c=sources.SourceClient();c.http.close()
        c.http=httpx.Client(transport=httpx.MockTransport(handler));clients.append(c)
        return c
    yield make
    for c in clients:c.http.close()


def test_html_error_has_safe_context_is_not_cached_or_retried(source_client):
    calls=[]
    def handler(request):
        calls.append(request)
        return httpx.Response(200,text='<html>private body</html>')
    c=source_client(handler)
    with pytest.raises(SourcePayloadError) as error:
        c.request('GET','https://user:password@api.bgm.tv/v0/characters/1?token=secret')
    message=str(error.value)
    assert 'api.bgm.tv/v0/characters/1' in message and '200' in message
    assert not any(word in message for word in ['password','secret','private body','user:'])
    assert len(calls)==1 and not list(c.cache.glob('*.json'))


def test_array_cache_stays_compatible_but_typed_cache_is_checked(source_client):
    calls=[]
    def handler(request):
        calls.append(request)
        return httpx.Response(200,json=[{'id':1}])
    c=source_client(handler);url='https://danbooru.donmai.us/posts.json'
    assert c.request('GET',url)==[{'id':1}]
    assert c.request('GET',url,expected_type=list)==[{'id':1}]
    with pytest.raises(SourcePayloadError,match='cache'):c.request('GET',url,expected_type=dict)
    assert len(calls)==1


@pytest.mark.parametrize('method,args,payload',[
    ('character',(1,),[]),('search_work',('title',),[]),
    ('search_work',('title',),{'data':None}),('work_characters',(1,),{}),
    ('posts',('tag',),{}),('anilist_candidates',('name',),{'data':{'Page':None}}),
])
def test_named_endpoint_shapes_fail_with_source_context(source_client,method,args,payload):
    c=source_client(lambda request:httpx.Response(200,json=payload))
    with pytest.raises(SourcePayloadError):getattr(c,method)(*args)


def test_http_access_denial_is_preserved_without_decode_or_cache(source_client):
    c=source_client(lambda request:httpx.Response(403,text='<html>denied</html>'))
    with pytest.raises(httpx.HTTPStatusError) as error:c.posts('tag')
    assert error.value.response.status_code==403 and not list(c.cache.glob('*.json'))


def test_valid_named_responses_remain_usable(source_client):
    c=source_client(lambda request:httpx.Response(200,json={'data':[{'id':1}]}))
    assert c.search_work('title')==[{'id':1}]
