"""Repair archive field parsing and persist exact franchise names for provenance checks."""
import json
import sys
import zipfile
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from backend.config import DATA
from backend.db import all_rows,connect
from backend.jobs import collection_lock
from backend.artifacts import write_json
from scripts.import_archive import lines,wiki_names,chinese_name

def main():
    with collection_lock():
        receipt=json.loads((DATA/'bangumi_archive/receipt.json').read_text(encoding='utf-8'))
        chars={r['id']:r for r in all_rows('characters')}
        works=all_rows('works');needed={s for w in works for s in w.get('franchise_subject_ids',[])}
        subjects={};changed=0
        with zipfile.ZipFile(DATA/'bangumi_archive'/receipt['name']) as z:
            for row in lines(z,'subject.jsonlines'):
                if row['id'] in needed:
                    subjects[row['id']]=[row['name'],row.get('name_cn',''),*wiki_names(row.get('infobox',''))]
            for row in lines(z,'character.jsonlines'):
                old=chars.get(str(row['id']))
                if old is None:continue
                cn=chinese_name(row.get('infobox',''))
                if not cn:cn=old.get('name_cn','') if not old.get('name_cn','').startswith('|') else ''
                aliases=wiki_names(row.get('infobox',''))
                if cn!=old.get('name_cn') or aliases!=old.get('aliases'):
                    old.update(name_cn=cn,aliases=aliases);changed+=1
        with connect() as c:
            c.executemany('UPDATE characters SET payload=? WHERE id=?',
                          [(json.dumps(r,ensure_ascii=False),cid) for cid,r in chars.items()])
        write_json(DATA/'franchise_names.json',{w['id']:list(dict.fromkeys(n for sid in w.get('franchise_subject_ids',[]) for n in subjects.get(sid,[]) if n)) for w in works})
        print(json.dumps({'repaired_character_records':changed,'franchise_name_sets':len(works)},ensure_ascii=False))

if __name__=='__main__':main()
