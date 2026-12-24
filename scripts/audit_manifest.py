"""Annotate existing images with copyright evidence; retain uncertain data for review."""
import json
import sys
from collections import Counter
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from backend.config import DATA
from backend.sources import SourceClient
from backend.provenance import WorkVerifier
from backend.jobs import collection_lock,check_pause
from backend.artifacts import write_json,write_text
from scripts.collect import read_manifest

def main():
    with collection_lock():
        rows=read_manifest(DATA/'manifest.jsonl');wanted={r['post_id'] for r in rows if r['source_site']=='danbooru'}
        posts={}
        for path in (DATA/'cache').glob('*.json'):
            try:cached=json.loads(path.read_text(encoding='utf-8'))
            except (OSError,ValueError):continue
            if isinstance(cached,list):
                for post in cached:
                    if isinstance(post,dict) and post.get('id') in wanted and 'tag_string_copyright' in post:posts[post['id']]=post
        client=SourceClient();verifier=WorkVerifier(client);counts=Counter()
        for i,row in enumerate(rows):
            check_pause()
            if row['source_site']!='danbooru':continue
            post=posts.get(row['post_id'])
            if post is None:post=client.request('GET',f'https://danbooru.donmai.us/posts/{int(row["post_id"])}.json')
            tags=post.get('tag_string_copyright','').split()
            row['copyright_tags']=tags
            row['work_verification']=verifier.match(row['character_id'],tags)
            counts[row['work_verification']['status']]+=1
            if i%100==0:print(json.dumps({'audited':i+1,'counts':dict(counts)}),flush=True)
        write_text(DATA/'manifest.jsonl',''.join(json.dumps(r,ensure_ascii=False)+'\n' for r in rows))
        write_json(DATA/'reports/provenance_audit.json',{'images':len(rows),'states':dict(counts),'method':'exact_franchise_alias_v1'})
        print(json.dumps(dict(counts)),flush=True)

if __name__=='__main__':main()
