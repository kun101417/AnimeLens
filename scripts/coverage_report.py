"""Export honest per-character coverage, including characters with no searchable images."""
from collections import Counter,defaultdict
from pathlib import Path
import csv
import json
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from backend.sample_quality import IDENTITY_HOLDS
from backend.config import DATA
from backend.db import all_rows,identity_ambiguities
from backend.vision import Gallery,NotReadyError
from scripts.collect import read_manifest
from backend.artifacts import snapshot_folder,write_json
from backend.jobs import locked_stage

@locked_stage
def main():
    raw=Counter(r['character_id'] for r in read_manifest(DATA/'manifest.jsonl'))
    split=defaultdict(Counter)
    path=snapshot_folder('features')/'records.json'
    for r in json.loads(path.read_text(encoding='utf-8')) if path.exists() else []:split[r['character_id']][r['split']]+=1
    gallery=Gallery();indexed=set()
    try:gallery.load();indexed={str(x) for x in gallery.labels}
    except NotReadyError:pass
    rows=[];counts=Counter();ambiguous=identity_ambiguities()
    quality=gallery.meta.get('sample_quality')
    for r in all_rows('characters'):
        cid=r['id']
        conflict=str(cid) in IDENTITY_HOLDS or str(cid) in ambiguous.get(r.get('danbooru_tag'),[])
        state='identity_needs_review' if conflict else 'indexed' if cid in indexed else ('insufficient_training_samples' if quality else 'awaiting_processing') if raw[cid] else 'mapped_no_images' if r.get('danbooru_tag') else 'tag_needs_review' if r.get('tag_status')=='needs_review' else 'awaiting_tag_mapping'
        counts[state]+=1
        rows.append({'character_id':cid,'name_cn':r.get('name_cn',''),'name':r['name'],
            'danbooru_tag':r.get('danbooru_tag') or '', 'state':state,'identity_review_required':conflict,'raw_images':raw[cid],
            'train_images':split[cid]['train'],'val_images':split[cid]['val'],'test_images':split[cid]['test']})
    folder=DATA/'reports';folder.mkdir(exist_ok=True)
    with (folder/'coverage.csv').open('w',encoding='utf-8-sig',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=list(rows[0]) if rows else ['character_id']);writer.writeheader();writer.writerows(rows)
    summary={'catalog_characters':len(rows),'raw_images':sum(raw.values()),'states':dict(counts),
             'indexed_characters':len(indexed),'target_images':200000}
    if quality:
        from backend.collection_policy import raw_image_limit
        summary.update(sample_quality=quality,target_images=raw_image_limit(json.loads((DATA/'collection_policy.json').read_text(encoding='utf-8'))))
    write_json(folder/'coverage_summary.json',summary)
    print(json.dumps(summary,ensure_ascii=False))

if __name__=='__main__':main()
