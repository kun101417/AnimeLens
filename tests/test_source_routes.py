import json

import httpx
import pytest

from backend import sources


def offline_route_probe(tmp_path,monkeypatch,config,override=None):
    monkeypatch.setattr(sources,'DATA',tmp_path)
    monkeypatch.setenv('HTTPS_PROXY','http://127.0.0.1:9')
    monkeypatch.setenv('HTTP_PROXY','http://127.0.0.1:9')
    monkeypatch.setenv('NO_PROXY','')
    monkeypatch.delenv('ANIMELENS_DIRECT_DANBOORU',raising=False)
    if override is not None:monkeypatch.setenv('ANIMELENS_DIRECT_DANBOORU',override)
    path=tmp_path/'runtime.json';path.write_text(json.dumps(config))
    original=path.read_bytes()
    # Exercise real HTTPX mount selection; replace network I/O only.
    monkeypatch.setattr(httpx.HTTPTransport,'handle_request',
        lambda self,request:httpx.Response(200,text=type(self._pool).__name__))
    client=sources.SourceClient()
    assert path.read_bytes()==original
    return client.http


def test_direct_route_is_limited_to_exact_https_source_and_cdn_hosts(tmp_path,monkeypatch):
    with offline_route_probe(tmp_path,monkeypatch,{'dml_device':1,'direct_danbooru':True}) as client:
        for host in ['danbooru.donmai.us','cdn.donmai.us','cdn-sfw.donmai.us']:
            assert client.get('https://'+host+'/sample').text=='ConnectionPool'
        for url in ['https://api.bgm.tv/v0/subjects/286','https://graphql.anilist.co',
                    'https://danbooru.donmai.us.other.example/sample','http://danbooru.donmai.us/sample']:
            assert client.get(url).text=='HTTPProxy'


@pytest.mark.parametrize('config,override,expected',[
    ({'direct_danbooru':True},'0','HTTPProxy'),
    ({'direct_danbooru':False},'1','ConnectionPool'),
    ({'dml_device':1},None,'HTTPProxy'),
    ({'direct_danbooru':'true'},None,'HTTPProxy'),
])
def test_explicit_override_and_default_routing(tmp_path,monkeypatch,config,override,expected):
    with offline_route_probe(tmp_path,monkeypatch,config,override) as client:
        assert client.get('https://danbooru.donmai.us/sample').text==expected
