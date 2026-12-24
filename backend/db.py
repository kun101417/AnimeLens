import json
import sqlite3
from contextlib import contextmanager
from urllib.parse import quote
from .config import DB, DATA
from .sample_quality import IDENTITY_HOLDS

@contextmanager
def connect():
    c = sqlite3.connect(DB, timeout=30)
    c.execute('PRAGMA journal_mode=WAL')
    try:
        yield c
        c.commit()
    finally:
        c.close()

def initialize():
    with connect() as c:
        c.executescript('''
        CREATE TABLE IF NOT EXISTS works(id TEXT PRIMARY KEY, payload TEXT NOT NULL);
        CREATE TABLE IF NOT EXISTS characters(id TEXT PRIMARY KEY, payload TEXT NOT NULL);
        CREATE TABLE IF NOT EXISTS relations(character_id TEXT, work_id TEXT, role TEXT,
            PRIMARY KEY(character_id,work_id));
        CREATE TABLE IF NOT EXISTS events(id INTEGER PRIMARY KEY, kind TEXT, message TEXT,
            created_at TEXT DEFAULT CURRENT_TIMESTAMP);
        ''')
        scope = DATA / 'scope.json'
        if scope.exists():
            c.executemany('INSERT OR IGNORE INTO works VALUES (?,?)',
                [(r['id'], json.dumps(r, ensure_ascii=False)) for r in json.loads(scope.read_text(encoding='utf-8'))])

def save(table, row):
    if table not in {'works', 'characters'}:
        raise ValueError('Unknown table')
    with connect() as c:
        c.execute(f'INSERT OR REPLACE INTO {table} VALUES (?,?)', (row['id'], json.dumps(row, ensure_ascii=False)))

def patch_character(cid,patch):
    """Merge owned fields atomically, preserving concurrent cross-site enrichment."""
    with connect() as c:
        c.execute('UPDATE characters SET payload=json_patch(payload,json(?)) WHERE id=?',
                  (json.dumps(patch,ensure_ascii=False),str(cid)))

def all_rows(table):
    if table not in {'works', 'characters'}:
        raise ValueError('Unknown table')
    with connect() as c:
        return [json.loads(r[0]) for r in c.execute(f'SELECT payload FROM {table} ORDER BY rowid')]

def get_character(cid):
    with connect() as c:
        row = c.execute('SELECT payload FROM characters WHERE id=?', (str(cid),)).fetchone()
        if not row:
            return None
        value = json.loads(row[0])
        value['identity_review_required']=str(cid) in IDENTITY_HOLDS or str(cid) in identity_ambiguities().get(value.get('danbooru_tag'),[])
        works = [dict(json.loads(p), role=role) for p, role in c.execute(
            'SELECT w.payload,r.role FROM relations r JOIN works w ON w.id=r.work_id WHERE r.character_id=?', (str(cid),))]
        works.sort(key=lambda w: (0 if w.get('role')=='主角' else 1, str(w.get('year') or '9999'), w.get('title','')))
        value['works'] = works
        if value.get('appearances'):
            value['appearances'] = sorted(
                value['appearances'],
                key=lambda a: (0 if a.get('role')=='主角' else 1, int(a.get('bangumi_id') or 0))
            )
        return value

def add_relation(cid, wid, role):
    with connect() as c:
        c.execute('INSERT OR REPLACE INTO relations VALUES (?,?,?)', (str(cid), wid, role))

def event(kind, message):
    with connect() as c:
        c.execute('INSERT INTO events(kind,message) VALUES (?,?)', (kind, message))

def identity_ambiguities():
    path=DATA/'reports/ambiguous_character_tags.json'
    if not path.exists():return {}
    return json.loads(path.read_text(encoding='utf-8')).get('tags',{})

def links(row):
    name = row.get('name_cn') or row['name']
    tag = row.get('danbooru_tag') if row.get('mapping_work_status')=='matched' else None
    if str(row.get('id')) in identity_ambiguities().get(tag,[]):tag=None
    result = [
        {'name': 'Bangumi', 'url': f'https://bgm.tv/character/{row["bangumi_id"]}'},
        {'name': '萌娘百科搜索', 'url': 'https://zh.moegirl.org.cn/index.php?search=' + quote(name)},
        {'name': 'AniList 搜索', 'url': 'https://anilist.co/search/characters?search=' + quote(row['name'])},
        {'name': 'Pixiv', 'url': 'https://www.pixiv.net/tags/' + quote(row['name'], safe='') + '/artworks'},
        {'name': 'Zerochan', 'url': 'https://www.zerochan.net/search?q=' + quote(name)},
    ]
    aid=row.get('external_ids',{}).get('anilist')
    if aid:
        result=[l if l['name']!='AniList 搜索' else {'name':'AniList','url':f'https://anilist.co/character/{int(aid)}'} for l in result]
    if tag:
        result += [{'name': 'Danbooru', 'url': 'https://danbooru.donmai.us/posts?tags=' + quote(tag + ' rating:g')},
                   {'name': 'Safebooru', 'url': 'https://safebooru.donmai.us/posts?tags=' + quote(tag)},
                   {'name': 'Yande.re', 'url': 'https://yande.re/post?tags=' + quote(tag)}]
    else:
        result += [{'name':'Danbooru 别名核对','url':'https://danbooru.donmai.us/wiki_pages?search%5Bother_names_match%5D='+quote(row['name'])},
                   {'name':'Safebooru 别名核对','url':'https://safebooru.donmai.us/wiki_pages?search%5Bother_names_match%5D='+quote(row['name'])},
                   {'name':'Yande.re 搜索','url':'https://yande.re/post?tags='+quote(row['name'])}]
    return result
