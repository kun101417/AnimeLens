"""Fetch typed public alias metadata in pages, avoiding per-character network searches."""
import json
import sqlite3
import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from backend.config import DATA
from backend.sources import SourceClient,normalize
from backend.jobs import collection_lock,check_pause
from backend.artifacts import write_json

def main():
    with collection_lock():
        client=SourceClient()
        with sqlite3.connect(DATA/'danbooru_names.sqlite3') as db:
            db.executescript('CREATE TABLE IF NOT EXISTS wikis(title TEXT PRIMARY KEY,payload TEXT);'
                             'CREATE TABLE IF NOT EXISTS aliases(name TEXT,title TEXT,PRIMARY KEY(name,title));'
                             'CREATE TABLE IF NOT EXISTS state(key TEXT PRIMARY KEY,value TEXT);')
            state=dict(db.execute('SELECT key,value FROM state'))
            if state.get('complete')=='true':print('Typed alias index already complete');return
            page=int(state.get('next_page','1'))
            while True:
                check_pause()
                rows=client.request('GET','https://danbooru.donmai.us/wiki_pages.json',params={
                    'search[tag][category]':4,'search[other_names_present]':'true','limit':1000,
                    'page':page,'only':'id,title,other_names,tag'})
                if not isinstance(rows,list):raise ValueError('Unexpected wiki response')
                for row in rows:
                    if row.get('tag',{}).get('category')!=4:raise ValueError('Source ignored category filter')
                    if row['tag'].get('is_deprecated') or not row['tag'].get('post_count'):continue
                    db.execute('INSERT OR REPLACE INTO wikis VALUES (?,?)',(row['title'],json.dumps(row,ensure_ascii=False)))
                    db.executemany('INSERT OR IGNORE INTO aliases VALUES (?,?)',
                                   [(normalize(n),row['title']) for n in row.get('other_names',[]) if n])
                page+=1
                complete=len(rows)<1000
                db.execute('INSERT OR REPLACE INTO state VALUES (?,?)',('next_page',str(page)))
                db.execute('INSERT OR REPLACE INTO state VALUES (?,?)',('complete','true' if complete else 'false'))
                db.commit()
                count=db.execute('SELECT COUNT(*) FROM wikis').fetchone()[0]
                write_json(DATA/'name_index_status.json',{'page':page-1,'character_wikis':count,'complete':complete})
                print(json.dumps({'page':page-1,'character_wikis':count,'complete':complete}),flush=True)
                if complete:break

if __name__=='__main__':main()
