"""Character names alone do not disambiguate identities across different works."""
import json
from .config import DATA
from .sources import normalize

def expected_work_names(row):
    path=DATA/'franchise_names.json'
    aliases=json.loads(path.read_text(encoding='utf-8')) if path.exists() else {}
    names=[a.get('title','') for a in row.get('appearances',[])]
    for work in row.get('works',[]):
        names.extend([work.get('title',''),work.get('name_jp',''),*aliases.get(work['id'],[])])
    return {normalize(name) for name in names if name}

def candidate_matches(row,candidate,work_names):
    if not isinstance(candidate,dict):return False
    names={normalize(n) for n in [row['name'],row.get('name_cn',''),*row.get('aliases',[])] if n}
    candidate_names=candidate.get('name') or {}
    other={normalize(n) for n in [candidate_names.get('full',''),candidate_names.get('native',''),*(candidate_names.get('alternative') or [])] if n}
    media_names={normalize(n) for m in (candidate.get('media') or {}).get('nodes',[]) or [] if isinstance(m,dict) and not m.get('isAdult')
                 for n in (m.get('title') or {}).values() if n}
    return bool(names & other and work_names & media_names)
