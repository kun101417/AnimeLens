"""Deterministic round-robin over scoped works, with mains first within each work."""
from collections import defaultdict,deque
from .db import connect,all_rows

def character_order(characters,relations,work_ids):
    lookup={r['id']:r for r in characters};buckets=defaultdict(list)
    for cid,wid,role in relations:
        if str(cid) in lookup:buckets[wid].append((role!='主角',int(cid),str(cid)))
    queues={wid:deque(cid for _,_,cid in sorted(rows)) for wid,rows in buckets.items()}
    seen=set();result=[]
    while True:
        added=False
        for wid in work_ids:
            queue=queues.get(wid)
            while queue and queue[0] in seen:queue.popleft()
            if queue:
                cid=queue.popleft();seen.add(cid);result.append(lookup[cid]);added=True
        if not added:break
    result.extend(lookup[cid] for cid in sorted(lookup,key=int) if cid not in seen)
    return result

def scoped_character_order(characters):
    with connect() as db:relations=list(db.execute('SELECT character_id,work_id,role FROM relations'))
    return character_order(characters,relations,[r['id'] for r in all_rows('works')])
