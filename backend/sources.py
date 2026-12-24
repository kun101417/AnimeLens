"""Read-only source clients. No authentication bypass and no implicit bulk AniList sync."""
import hashlib
import json
import re
import time
import unicodedata
import os
import sqlite3
import httpx
from .config import DATA, USER_AGENT
from .source_payload import decode_payload,validate_payload

class SourceClient:
    def __init__(self):
        mounts = None
        rt = {}
        rp = DATA / 'runtime.json'
        if rp.exists():
            try:
                rt = json.loads(rp.read_text(encoding='utf-8'))
                if not isinstance(rt, dict):
                    rt = {}
            except (json.JSONDecodeError, OSError):
                rt = {}
        env = os.environ.get('ANIMELENS_DIRECT_DANBOORU')
        direct = (env == '1') if env is not None else (rt.get('direct_danbooru') is True)
        if direct:
            mounts = {
                'https://danbooru.donmai.us': httpx.HTTPTransport(proxy=None),
                'https://cdn.donmai.us': httpx.HTTPTransport(proxy=None),
                'https://cdn-sfw.donmai.us': httpx.HTTPTransport(proxy=None),
            }
        self.http = httpx.Client(timeout=40, follow_redirects=True,
                                headers={'User-Agent': USER_AGENT}, mounts=mounts)
        self.last = {}
        self.cache = DATA / 'cache'
        self.cache.mkdir(exist_ok=True)

    def request(self, method, url, expected_type=None, **kwargs):
        key = hashlib.sha256(json.dumps([method,url,kwargs],sort_keys=True).encode()).hexdigest()
        path = self.cache / f'{key}.json'
        if path.exists():
            try:return validate_payload(json.loads(path.read_text(encoding='utf-8')),expected_type,url)
            except json.JSONDecodeError:path.replace(path.with_suffix('.invalid-json'))
        host = httpx.URL(url).host
        for attempt in range(4):
            interval=2.1 if host=='graphql.anilist.co' else 1.05
            time.sleep(max(0, self.last.get(host, 0) + interval - time.monotonic()))
            self.last[host] = time.monotonic()
            try:
                res = self.http.request(method, url, **kwargs)
                if res.status_code in {429, 500, 502, 503, 504}:
                    if attempt == 3:
                        res.raise_for_status()
                    delay = res.headers.get('Retry-After', '')
                    time.sleep(min(60, max(2 ** (attempt+1), float(delay) if delay.isdigit() else 0)))
                    continue
                res.raise_for_status()
                obj = decode_payload(res,expected_type)
                temporary=path.with_suffix(f'.{os.getpid()}.tmp')
                temporary.write_text(json.dumps(obj, ensure_ascii=False), encoding='utf-8')
                os.replace(temporary,path)
                return obj
            except (httpx.TimeoutException, httpx.NetworkError):
                if attempt == 3:
                    raise
                time.sleep(2 ** attempt)
        raise RuntimeError('Retry limit exhausted')

    def search_work(self, keyword):
        url='https://api.bgm.tv/v0/search/subjects?limit=10'
        result=self.request('POST',url,expected_type=dict,json={'keyword':keyword,'filter':{'type':[2]}})
        return validate_payload(result.get('data',[]),list,url,status='decoded')

    def work_characters(self, sid):
        return self.request('GET', f'https://api.bgm.tv/v0/subjects/{int(sid)}/characters',expected_type=list)

    def character(self, cid):
        return self.request('GET', f'https://api.bgm.tv/v0/characters/{int(cid)}',expected_type=dict)

    def anilist_candidates(self, name):
        query='''query ($search: String) { Page(page:1,perPage:5) { characters(search:$search) {
          id name { full native alternative } siteUrl image { large }
          media(perPage:5,type:ANIME) { nodes { id title { native romaji english } siteUrl isAdult } }
        } } }'''
        result=self.request('POST','https://graphql.anilist.co',expected_type=dict,json={'query':query,'variables':{'search':name}})
        if result.get('errors'):raise ValueError('AniList returned a GraphQL error')
        url='https://graphql.anilist.co'
        data=validate_payload(result.get('data',{}),dict,url,status='decoded')
        page=validate_payload(data.get('Page',{}),dict,url,status='decoded')
        return validate_payload(page.get('characters',[]),list,url,status='decoded')

    def find_danbooru_tag(self, names):
        path=DATA/'danbooru_names.sqlite3'
        if path.exists():
            with sqlite3.connect(path) as db:
                state=dict(db.execute('SELECT key,value FROM state'))
                for name in dict.fromkeys(n for n in names if n):
                    rows=list(db.execute('SELECT w.payload FROM aliases a JOIN wikis w ON a.title=w.title WHERE a.name=?',(normalize(name),)))
                    if len(rows)==1:return json.loads(rows[0][0])
                    if len(rows)>1:return None
                if state.get('complete')=='true':return None
        matches = {}
        for name in dict.fromkeys(n for n in names if n):
            # The API search is fuzzy; verify exact aliases locally before accepting.
            rows = self.request('GET', 'https://danbooru.donmai.us/wiki_pages.json',
                                expected_type=list,params={'search[other_names_match]':name, 'limit':20})
            for r in rows:
                if not r.get('is_deleted') and normalize(name) in [normalize(n) for n in r.get('other_names', [])]:
                    matches[r['title']] = r
            typed={}
            for title,wiki in matches.items():
                tags=self.request('GET','https://danbooru.donmai.us/tags.json',expected_type=list,params={'search[name_matches]':title,'limit':5})
                if any(t['name']==title and t.get('category')==4 and not t.get('is_deprecated') for t in tags):typed[title]=wiki
            if len(typed)==1:return next(iter(typed.values()))
            if len(typed)>1:return None
            matches={}
        return None

    def posts(self, tag, before=None, limit=100):
        # General-rated, single-character artwork only. Labels on group artwork are not crop labels.
        # Filter the character-tag count at the source to avoid spending the
        # page budget on group posts. The collector still verifies exact labels.
        params = {'tags':f'{tag} rating:g chartags:1', 'limit':limit}
        if before:
            params['page'] = f'b{int(before)}'
        return self.request('GET', 'https://danbooru.donmai.us/posts.json', expected_type=list,params=params)

def normalize(s):
    return re.sub(r'[\W_]+', '', unicodedata.normalize('NFKC',s).lower())
