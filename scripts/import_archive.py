"""Build the scoped catalog from Bangumi's official archive, with franchise expansion."""
from collections import defaultdict,deque
from difflib import SequenceMatcher
from pathlib import Path
import hashlib
import json
import re
import sys
import zipfile
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from backend.config import DATA
from backend.db import initialize,all_rows,connect
from backend.sources import normalize

def wiki_names(box):
    aliases=[]
    for match in re.finditer(r'^\|[ \t]*(?:别名|简体中文名|中文名)[ \t]*=[ \t]*(.*)',box,re.M):
        value=match.group(1).strip()
        if value=='{':
            end=box.find('\n}',match.end())
            block=box[match.end():end if end!=-1 else match.end()]
            aliases.extend(m.split('|')[-1].strip() for m in re.findall(r'\[([^\[\]]*)\]',block))
        elif value:
            aliases.append(value)
    return list(dict.fromkeys(a for a in aliases if a))

def chinese_name(box):
    m=re.search(r'^\|[ \t]*(?:简体中文名|中文名)[ \t]*=[ \t]*([^\r\n{]*)',box,re.M)
    return m.group(1).strip() if m else ''

def lines(z,name):
    with z.open(name) as f:
        for line in f:
            if line.strip():yield json.loads(line)

def main():
    initialize()
    folder=DATA/'bangumi_archive'
    receipt=json.loads((folder/'receipt.json').read_text(encoding='utf-8'))
    archive=folder/receipt['name']
    expected=receipt['digest'].removeprefix('sha256:')
    if hashlib.file_digest(archive.open('rb'),'sha256').hexdigest()!=expected:
        raise ValueError('Archive checksum mismatch')
    works=all_rows('works');old={c['id']:c for c in all_rows('characters')}
    override_path=DATA/'work_overrides.json'
    overrides=json.loads(override_path.read_text(encoding='utf-8')) if override_path.exists() else {}
    with zipfile.ZipFile(archive) as z:
        subjects={};lookup=defaultdict(set)
        for r in lines(z,'subject.jsonlines'):
            if r['type']!=2:continue
            names=[r['name'],r.get('name_cn',''),*wiki_names(r.get('infobox',''))]
            subjects[r['id']]={'id':r['id'],'name':r['name'],'name_cn':r.get('name_cn',''),
                               'date':r.get('date'),'names':names,'nsfw':r.get('nsfw',False)}
            for n in names:
                if n:lookup[normalize(n)].add(r['id'])
        print(f'{len(subjects)} animation subjects loaded',flush=True)
        matched=[];reviews=[]
        for w in works:
            sid=overrides.get(w['title']) or w.get('bangumi_id')
            evidence='reviewed_override' if w['title'] in overrides else 'previous_exact_match'
            if not sid:
                candidates=lookup.get(normalize(w['title']),set())
                year=w['year'][:4]
                same=[s for s in candidates if (subjects[s]['date'] or '').startswith(year)]
                candidates=same or list(candidates)
                if len(candidates)==1:
                    sid=candidates[0];evidence='archive_exact_name_or_alias'
            if not sid or sid not in subjects:
                # Present candidates, but do not silently accept fuzzy title matches.
                near=[]
                for s in subjects.values():
                    if not (s['date'] or '').startswith(w['year'][:4]):continue
                    ratio=max((SequenceMatcher(None,normalize(w['title']),normalize(n)).ratio() for n in s['names'] if n),default=0)
                    if ratio>.45:near.append((ratio,s))
                near.sort(key=lambda v:-v[0])
                w.update(status='needs_review',candidates=[{'id':s['id'],'name':s['name'],
                     'name_cn':s['name_cn'],'date':s['date'],'similarity':round(v,3)} for v,s in near[:8]])
                reviews.append(w);continue
            w.update(bangumi_id=sid,name_jp=subjects[sid]['name'],status='synced',match_evidence=evidence,
                     archive=receipt['name'],archive_sha256=expected)
            matched.append(w)
        graph=defaultdict(set)
        # Constants: https://github.com/bangumi/common/blob/master/subject_relations.yml
        permitted={2,3,4,5,6,10,11,12}
        for r in lines(z,'subject-relations.jsonlines'):
            a,b=r['subject_id'],r['related_subject_id']
            if r['relation_type'] in permitted and a in subjects and b in subjects:
                graph[a].add(b);graph[b].add(a)
        subject_to_scope=defaultdict(list)
        for w in matched:
            visited={w['bangumi_id']};queue=deque(visited)
            while queue:
                for sid in graph[queue.popleft()]:
                    date=subjects[sid]['date'] or ''
                    if sid not in visited and date and date<='2026-12-31':
                        visited.add(sid);queue.append(sid)
            w['franchise_subject_ids']=sorted(visited)
            for sid in visited:subject_to_scope[sid].append(w['id'])
        relations={};appears=defaultdict(list);needed=set();work_cast=defaultdict(set)
        for r in lines(z,'subject-characters.jsonlines'):
            if r['subject_id'] not in subject_to_scope or r['type'] not in {1,2}:continue
            cid=str(r['character_id']);sid=r['subject_id'];needed.add(cid)
            appears[cid].append({'bangumi_id':sid,'title':subjects[sid]['name_cn'] or subjects[sid]['name'],
                                  'role':'主角' if r['type']==1 else '配角'})
            for wid in subject_to_scope[sid]:
                key=(cid,wid);role='主角' if r['type']==1 else '配角'
                if relations.get(key)!='主角':relations[key]=role
                work_cast[wid].add(cid)
        characters=[];excluded=set()
        for r in lines(z,'character.jsonlines'):
            cid=str(r['id'])
            if cid not in needed:continue
            if r.get('role')!=1:
                excluded.add(cid);continue
            row=old.get(cid,{'id':cid,'bangumi_id':r['id'],'image':None,
                            'attributes':[],'danbooru_tag':None,'tag_status':'pending'})
            if not row.get('image'):
                row['image']=f'https://api.bgm.tv/v0/characters/{r["id"]}/image?type=medium'
            row.update(name=r['name'],name_cn=chinese_name(r.get('infobox','')) or row.get('name_cn',''),
                        aliases=wiki_names(r.get('infobox','')),summary=r.get('summary',''),
                        metadata_source='https://github.com/bangumi/Archive',archive=receipt['name'],
                        appearances=appears[cid],character_type='person')
            characters.append(row)
        valid={c['id'] for c in characters}
        for w in matched:
            w['character_count']=len(work_cast[w['id']]&valid)
        with connect() as c:
            # Rebuild only this project's generated catalog; preserve enrichment above.
            c.execute('DELETE FROM relations');c.execute('DELETE FROM characters')
            c.executemany('INSERT INTO characters VALUES (?,?)',[(r['id'],json.dumps(r,ensure_ascii=False)) for r in characters])
            c.executemany('INSERT INTO relations VALUES (?,?,?)',[(cid,wid,role) for (cid,wid),role in relations.items() if cid in valid])
            c.executemany('INSERT OR REPLACE INTO works VALUES (?,?)',[(w['id'],json.dumps(w,ensure_ascii=False)) for w in works])
        report={'archive':receipt['name'],'archive_sha256':expected,'scope_titles':len(works),
                'matched_titles':len(matched),'review_titles':len(reviews),'characters':len(characters),
                'related_animation_subjects':len(subject_to_scope),'excluded_non_person_records':len(excluded),
                'franchise_relation_types':sorted(permitted),'related_release_cutoff':'2026-12-31'}
        (DATA/'catalog_report.json').write_text(json.dumps(report,ensure_ascii=False,indent=2),encoding='utf-8')
        (DATA/'work_review.json').write_text(json.dumps(reviews,ensure_ascii=False,indent=2),encoding='utf-8')
        print(json.dumps(report,ensure_ascii=False),flush=True)
        for w in reviews:print('REVIEW',w['title'],[(s['id'],s['name_cn'],s['name']) for s in w['candidates'][:2]],flush=True)

if __name__=='__main__':main()
