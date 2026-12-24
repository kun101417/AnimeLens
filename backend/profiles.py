"""Rebuild appearance profiles only from verified training images."""
import json
from collections import Counter,defaultdict
from .db import connect
from .search import TAG_ZH

_LOWER_THRESHOLD_LABELS = {'黑丝', '白丝', '萝莉', '御姐', '大叔', '老年'}
_JK_TAGS = {'school_uniform', 'serafuku', 'pleated_skirt', 'blazer', 'jk'}


def _row_labels(tags):
    tset = set(tags)
    labels = set()
    is_boy = '1boy' in tset and '1girl' not in tset
    is_girl = '1girl' in tset
    for t in tset:
        zh = TAG_ZH.get(t)
        if not zh:
            continue
        if zh == '萝莉' and is_boy:
            continue
        if zh == '大叔' and is_girl and '1boy' not in tset:
            continue
        if zh == 'JK':
            continue
        labels.add(zh)
    if is_girl and (tset & _JK_TAGS):
        labels.add('JK')
    return labels


def refresh_profiles(records):
    verified=defaultdict(list);training=defaultdict(list)
    for row in records:
        if row.get('source_site')=='danbooru' and row.get('work_verification',{}).get('status')!='matched':continue
        verified[str(row['character_id'])].append(row)
        if row.get('split')=='train':training[str(row['character_id'])].append(row)
    updates=[]
    with connect() as db:
        rows=list(db.execute("SELECT id,payload FROM characters WHERE json_extract(payload,'$.danbooru_tag') IS NOT NULL"))
        for cid,payload in rows:
            info=json.loads(payload);owned=training[cid]
            counts=Counter(t for row in owned for t in set(row.get('tags',[])) if t in TAG_ZH)
            label_counts=Counter(lb for row in owned for lb in _row_labels(row.get('tags',[])))
            attributes=[]
            if len(owned)>=5:
                for lb,n in label_counts.items():
                    req=.35 if lb in _LOWER_THRESHOLD_LABELS else .6
                    if n/len(owned)>=req:
                        attributes.append(lb)
            attributes=sorted(set(attributes+info.get('manual_attributes',[])))
            evidence={'images':len(owned),'minimum_frequency':.6,'split':'train','counts':dict(counts)}
            updates.append((json.dumps(attributes,ensure_ascii=False),json.dumps(evidence,ensure_ascii=False),
                            'matched' if verified[cid] else 'unconfirmed',cid))
        db.executemany("UPDATE characters SET payload=json_set(payload,'$.attributes',json(?),'$.attribute_evidence',json(?),'$.mapping_work_status',?) WHERE id=?",updates)
    return {'profiles_rebuilt':len(updates),'verified_character_ids':sum(bool(items) for items in verified.values())}
