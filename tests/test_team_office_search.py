"""复现 backend/search.py 的中文文字检索行为（纯函数，无网络/数据库）。

复现命令：
    .venv\\Scripts\\python.exe -m pytest -q tests/team_office_search.py

协作者提交时有 1 个失败用例：口语化否定残留「不」，导致结果为空。
主机复现后由 GLM-5.4 修复，现保留为回归测试，并补充边界覆盖。
"""
from backend.search import search
import pytest

ROWS = [
    {"name": "pinako_rockbell", "name_cn": "皮纳可", "aliases": [],
     "work_titles": ["钢之炼金术师"], "attributes": ["眼镜", "白发"],
     "danbooru_tag": "pinako_rockbell"},
    {"name": "sasada_jun", "name_cn": "笹田纯", "aliases": [],
     "work_titles": ["夏目友人帐"], "attributes": ["眼镜"],
     "danbooru_tag": "sasada_jun"},
    {"name": "zastin", "name_cn": "萨斯丁", "aliases": [],
     "work_titles": ["出包王女"], "attributes": ["剑"],
     "danbooru_tag": "zastin"},
]


def _names(query, **kwargs):
    return [row["name"] for row in search(ROWS, query, **kwargs)]


def test_plain_negation_excludes_attribute():
    """「不是眼镜」被正确解析为否定，只返回不戴眼镜的角色。"""
    assert _names("不是眼镜") == ["zastin"]


def test_negation_with_verb_is_silently_ignored():
    """复现缺陷：带动词的口语否定「不戴眼镜的角色」应等价于「不是眼镜」。

    期望：排除两个戴眼镜角色，返回 zastin。
    实际：search() 把「不」当成剩余关键词，返回空列表。
    """
    result = _names("不戴眼镜的角色")
    assert result == ["zastin"], (
        "口语否定未被识别，实际返回 %r；期望 ['zastin']" % (result,)
    )


def test_work_filter_scopes_results():
    """work 参数按作品标题精确过滤。"""
    assert _names("眼镜", work="夏目友人帐") == ["sasada_jun"]


def test_literal_name_is_not_expanded_into_attributes():
    """与角色名完全相同的查询走 literal 分支，不做属性词替换。"""
    assert _names("zastin") == ["zastin"]


@pytest.mark.parametrize('query',['不戴着眼镜的角色','不佩戴眼镜的角色','不要眼镜'])
def test_colloquial_negation_variants(query):
    assert _names(query)==['zastin']


def test_negative_and_positive_traits_keep_work_and_name_constraints():
    rows=ROWS+[dict(ROWS[2],name='uniform',attributes=['校服'])]
    assert [r['name'] for r in search(rows,'不穿校服的角色')]==[r['name'] for r in ROWS]
    assert _names('眼镜')==['pinako_rockbell','sasada_jun']
    assert _names('白发 不戴眼镜')==[]
    assert _names('不戴眼镜',work='夏目友人帐')==[]
    literal=[dict(ROWS[2],name='不戴眼镜')]
    assert search(literal,'不戴眼镜')[0]['name']=='不戴眼镜'


@pytest.mark.parametrize('query',['不要眼镜和白发','不是眼镜也不是白发','不戴眼镜且不白发'])
def test_second_round_connected_negation(query):
    assert _names(query)==['zastin']


def test_connector_parsing_preserves_names_and_positive_traits():
    assert _names('白发和眼镜')==['pinako_rockbell']
    row=dict(ROWS[2],name='和泉',attributes=['眼镜'])
    assert search([row],'眼镜 和泉')[0]['name']=='和泉'
    literal=dict(ROWS[2],name='眼镜和白发')
    assert search([literal],'眼镜和白发')[0]['name']=='眼镜和白发'
    from backend.attribute_query import normalize_attribute_connectors
    assert normalize_attribute_connectors('不眼镜 白发',['眼镜','白发'])=='不眼镜 白发'
