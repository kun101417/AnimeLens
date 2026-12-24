"""Build identity review rows from ambiguity groups."""
from urllib.parse import quote


def identity_review_rows(ambiguities, characters, manifest_rows):
    meta = {}
    for ch in characters:
        meta[str(ch.get('id'))] = ch
    verified = {}
    for row in manifest_rows:
        if (row.get('source_site') == 'danbooru'
                and (row.get('work_verification') or {}).get('status') == 'matched'):
            key = (row.get('character_tag'), str(row.get('character_id')))
            verified[key] = verified.get(key, 0) + 1
    pairs = set()
    for tag, ids in ambiguities.items():
        for cid in ids:
            pairs.add((tag, str(cid)))
    rows = []
    for tag, cid in sorted(pairs):
        ch = meta.get(cid, {})
        bangumi_id = ch.get('bangumi_id')
        name = ch.get('name')
        name_cn = ch.get('name_cn')
        rows.append({
            'tag': tag,
            'character_id': cid,
            'name': name if name is not None else '',
            'name_cn': name_cn if name_cn is not None else '',
            'bangumi_url': 'https://bgm.tv/character/{}'.format(bangumi_id) if bangumi_id else '',
            'danbooru_wiki_url': 'https://danbooru.donmai.us/wiki_pages/' + quote(tag, safe=''),
            'verified_images': verified.get((tag, cid), 0),
            'review_status': '待核对',
            'evidence_url': '',
            'notes': '',
        })
    return rows
