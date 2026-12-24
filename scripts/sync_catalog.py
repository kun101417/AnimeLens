"""Import all main/supporting characters from exact-matched Bangumi works. Resumable."""
import argparse
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from backend.db import initialize, all_rows, save, add_relation, event
from backend.sources import SourceClient, normalize

def sync(limit=None):
    initialize()
    client = SourceClient()
    existing = {r['id']:r for r in all_rows('characters')}
    count = 0
    for work in all_rows('works'):
        if work['status'] == 'synced':
            continue
        if limit is not None and count >= limit:
            break
        try:
            rows = client.search_work(work['title'])
            exact = [r for r in rows if normalize(work['title']) in {normalize(r.get('name_cn','')),normalize(r['name'])}]
            # Prefer the listed year when multiple adaptations have exactly the same name.
            year = work['year'][:4]
            same_year = [r for r in exact if (r.get('date') or '').startswith(year)]
            matches = same_year or exact
            if work.get('bangumi_id'):
                sid = work['bangumi_id']
                selected = next((r for r in rows if r['id'] == sid), {})
            elif len(matches) == 1:
                selected = matches[0]
                sid = selected['id']
            else:
                work.update(status='needs_review', candidates=[{
                    'id':r['id'],'name':r['name'],'name_cn':r.get('name_cn'), 'date':r.get('date')
                } for r in rows])
                save('works',work)
                print(f'REVIEW {work["title"]}',flush=True)
                count += 1
                continue
            work.update(bangumi_id=sid,name_jp=selected.get('name',''),image=selected.get('images',{}).get('common'),status='syncing')
            save('works',work)
            n = 0
            for row in client.work_characters(sid):
                if row.get('relation') not in {'主角','配角'}:
                    continue
                cid = str(row['id'])
                character = existing.get(cid, {'id':cid,'bangumi_id':row['id'],
                    'name':row['name'],'name_cn':'','aliases':[], 'attributes':[],
                    'summary':row.get('summary',''), 'image':row.get('images',{}).get('medium'),
                    'danbooru_tag':None, 'tag_status':'pending', 'metadata_source':f'https://api.bgm.tv/v0/subjects/{sid}/characters'})
                save('characters',character)
                existing[cid] = character
                add_relation(cid,work['id'],row['relation'])
                n += 1
            work.update(status='synced', character_count=n)
            save('works',work)
            print(f'OK {work["title"]} / {n} characters / {len(existing)} total',flush=True)
            count += 1
        except Exception as e:
            event('catalog_error', f'{work["title"]}: {type(e).__name__}: {e}')
            print(f'ERROR {work["title"]}: {e}',flush=True)
            count += 1

if __name__ == '__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--limit',type=int)
    a=p.parse_args()
    sync(a.limit)
