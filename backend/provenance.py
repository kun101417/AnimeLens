"""Cross-work namesakes require matching copyright evidence before training."""
import json
from collections import defaultdict
from .config import DATA
from .db import all_rows,connect
from .sources import normalize

class WorkVerifier:
    def __init__(self,client):
        self.client=client
        path=DATA/'franchise_names.json'
        names=json.loads(path.read_text(encoding='utf-8')) if path.exists() else {}
        self.work_names={w['id']:{normalize(n) for n in [w['title'],w.get('name_jp',''),*names.get(w['id'],[])] if n} for w in all_rows('works')}
        self.character_works=defaultdict(set)
        with connect() as c:
            for cid,wid in c.execute('SELECT character_id,work_id FROM relations'):
                self.character_works[str(cid)].add(wid)
        self.copyright_names={}
        source_path=DATA/'priority_series_sources.json'
        source_config=json.loads(source_path.read_text(encoding='utf-8')) if source_path.exists() else {}
        self.priority_approvals=source_config.get('approvals',{})
        self.priority_wiki_ids=source_config.get('wiki_ids',{})
        self.priority_character_tags={str(r['id']):r.get('danbooru_tag') for r in all_rows('characters')} if self.priority_approvals else {}
        self.copyright_wiki_ids={}

    def match(self,cid,tags):
        wiki_ids=getattr(self,'copyright_wiki_ids',{})
        self.copyright_wiki_ids=wiki_ids
        expected=set().union(*(self.work_names.get(w,set()) for w in self.character_works.get(str(cid),[])))
        for tag in tags:
            if tag not in self.copyright_names:
                rows=self.client.request('GET','https://danbooru.donmai.us/wiki_pages.json',
                                         expected_type=list,params={'search[title]':tag,'limit':5})
                exact=[r for r in rows if r.get('title')==tag and not r.get('is_deleted')]
                wiki_ids[tag]={r.get('id') for r in exact}
                self.copyright_names[tag]={normalize(n) for r in exact for n in [r['title'],*r.get('other_names',[])] if n}
            common=expected & self.copyright_names[tag]
            if common:return {'status':'matched','copyright_tag':tag,'matched_names':sorted(common),'method':'exact_franchise_alias_v1'}
            approval=getattr(self,'priority_approvals',{}).get(str(cid),{})
            if (tag in approval.get('copyright_tags',[]) and approval.get('character_tag')
                    and getattr(self,'priority_character_tags',{}).get(str(cid))==approval['character_tag']
                    and getattr(self,'priority_wiki_ids',{}).get(tag) in wiki_ids.get(tag,set())):
                return {'status':'matched','copyright_tag':tag,'matched_names':[tag],
                        'method':'verified_priority_franchise_v1','scope':'franchise'}
        return {'status':'needs_review','copyright_tags':list(tags),'method':'exact_franchise_alias_v1'}
