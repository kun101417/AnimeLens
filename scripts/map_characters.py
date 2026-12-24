"""Map scoped aliases from the completed typed index with work-aware disambiguation."""
from collections import Counter, defaultdict
import json
import sqlite3
import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from backend.config import DATA
from backend.sources import normalize
from backend.db import all_rows,connect
from backend.jobs import collection_lock,check_pause
from backend.artifacts import write_json
from backend.tag_disambiguation import select_danbooru_wiki


def main():
    with collection_lock(),sqlite3.connect(DATA/'danbooru_names.sqlite3') as index:
        if dict(index.execute('SELECT key,value FROM state')).get('complete')!='true':
            raise ValueError('Finish sync_danbooru_names.py first')
        fnames_path=DATA/'franchise_names.json'
        fnames=json.loads(fnames_path.read_text(encoding='utf-8')) if fnames_path.exists() else {}
        work_names={w['id']:{n for n in [w['title'],w.get('name_jp',''),*fnames.get(w['id'],[])] if n}
                    for w in all_rows('works')}
        char_works=defaultdict(set)
        with connect() as db:
            for cid,wid in db.execute('SELECT character_id,work_id FROM relations'):
                char_works[str(cid)].add(wid)

        def lookup(norm_name):
            rows=index.execute('SELECT w.payload FROM aliases a JOIN wikis w ON a.title=w.title WHERE a.name=?',(norm_name,))
            return [json.loads(p) for (p,) in rows]

        changes=[];unmapped=0;strategies=Counter();newly_mapped_ids=[]
        for row in all_rows('characters'):
            check_pause()
            if row.get('danbooru_tag'):continue
            expected=set().union(*(work_names.get(w,set()) for w in char_works.get(str(row['id']),[])))
            names=[row['name'],row.get('name_cn',''),*row.get('aliases',[])]
            found,strategy=select_danbooru_wiki(names,expected,lookup,normalize)
            if found:
                row.update(danbooru_tag=found['title'],tag_status=strategy,mapping_evidence={
                    'wiki_id':found['id'],'aliases':found.get('other_names',[]),'method':strategy,
                    'url':'https://danbooru.donmai.us/wiki_pages/'+found['title']})
                changes.append((json.dumps(row,ensure_ascii=False),row['id']))
                strategies[strategy]+=1
                newly_mapped_ids.append(str(row['id']))
            else:
                unmapped+=1
        with connect() as db:
            db.executemany('UPDATE characters SET payload=? WHERE id=?',changes)
        report={'new_mappings':len(changes),'unmapped':unmapped,'strategies':dict(strategies),
                'newly_mapped_ids':newly_mapped_ids,
                'note':'Exact and work-disambiguated aliases identify candidates; copyright evidence is still required for every Danbooru training image.'}
        write_json(DATA/'reports/name_mapping.json',report)
        print(json.dumps({'new_mappings':len(changes),'unmapped':unmapped,'strategies':dict(strategies)},ensure_ascii=False),flush=True)


if __name__=='__main__':
    main()
