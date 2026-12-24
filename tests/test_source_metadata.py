import pytest
from scripts.prepare_dataset import source_key


@pytest.mark.parametrize('source',[
    'https://[artist.example/path',
    'https://example.com／@other.example/art',
    'Artist original upload [not a URL]',
])
def test_unparseable_source_keeps_exact_group_without_crashing(source):
    assert source_key({'original_source':source})==source


def test_pixiv_query_identity_is_preserved():
    assert source_key({'original_source':'https://www.pixiv.net/member_illust.php?mode=medium&illust_id=123'})=='www.pixiv.net/member_illust.php?mode=medium&illust_id=123'
