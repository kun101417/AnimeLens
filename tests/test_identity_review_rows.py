import copy
from urllib.parse import quote

from backend.identity_review import identity_review_rows


def _rows():
    return [
        {'source_site': 'danbooru', 'character_tag': 'asuka', 'character_id': 1,
         'work_verification': {'status': 'matched'}},
        {'source_site': 'danbooru', 'character_tag': 'asuka', 'character_id': '1',
         'work_verification': {'status': 'matched'}},
        {'source_site': 'danbooru', 'character_tag': 'asuka', 'character_id': 1,
         'work_verification': {'status': 'pending'}},
        {'source_site': 'danbooru', 'character_tag': 'other', 'character_id': 1,
         'work_verification': {'status': 'matched'}},
        {'source_site': 'konachan', 'character_tag': 'asuka', 'character_id': 1,
         'work_verification': {'status': 'matched'}},
    ]


def test_rows_sorted_counted_and_encoded():
    ambiguities = {'明日香 (eva)': [2, 1, 1], 'asuka': [1]}
    characters = [{'id': 1, 'name': 'Asuka', 'bangumi_id': 10},
                  {'id': '2', 'name': None, 'bangumi_id': 20}]
    rows = identity_review_rows(ambiguities, characters, _rows())
    assert [r['tag'] for r in rows] == ['asuka', '明日香 (eva)', '明日香 (eva)']
    assert [r['character_id'] for r in rows] == ['1', '1', '2']
    assert rows[0]['verified_images'] == 2
    assert rows[1]['name'] == 'Asuka'
    assert rows[1]['bangumi_url'] == 'https://bgm.tv/character/10'
    assert rows[2]['name'] == ''
    assert rows[2]['bangumi_url'] == 'https://bgm.tv/character/20'
    for r in rows:
        assert r['review_status'] == '待核对'
        assert r['evidence_url'] == '' and r['notes'] == ''
        assert r['danbooru_wiki_url'] == 'https://danbooru.donmai.us/wiki_pages/' + quote(r['tag'], safe='')
    assert rows[1]['danbooru_wiki_url'].endswith(quote('明日香 (eva)', safe=''))


def test_missing_metadata_and_same_cid_in_two_groups():
    rows = identity_review_rows({'a': [7], 'b': [7]}, [], [])
    assert len(rows) == 2
    assert all(r['name'] == '' and r['bangumi_url'] == '' and r['verified_images'] == 0 for r in rows)


def test_inputs_not_mutated():
    ambiguities = {'asuka': [1, 1]}
    characters = [{'id': 1, 'name': 'Asuka', 'name_cn': None}]
    manifest = _rows()
    snaps = copy.deepcopy((ambiguities, characters, manifest))
    identity_review_rows(ambiguities, characters, manifest)
    assert (ambiguities, characters, manifest) == snaps
