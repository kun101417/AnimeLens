"""复现异常来源字段与跨作品同名人物判定（纯函数，无网络/数据库）。

复现命令：
    .venv\\Scripts\\python.exe -m pytest -q tests/team_office_sources.py

协作者提交时 null 来源会因直接 .strip() 抛 AttributeError。
主机复现后由 GLM-5.4 修复，现保留为回归测试，并补充非字符串覆盖。
"""
from backend.matching import candidate_matches, expected_work_names
from scripts.prepare_dataset import source_key
import pytest


def test_missing_source_field_is_treated_as_absent():
    """缺少 original_source 字段时返回 None（当前行为，正确）。"""
    assert source_key({}) is None


def test_malformed_string_source_is_preserved():
    """无法解析的字符串来源原样保留，不抛异常（当前行为，正确）。"""
    value = "https://[artist.example/path"
    assert source_key({"original_source": value}) == value


def test_null_original_source_crashes_instead_of_being_treated_as_missing():
    """复现缺陷：null 来源应与「字段缺失」一致地返回 None，实际抛 AttributeError。"""
    assert source_key({"original_source": None}) is None


@pytest.mark.parametrize('value',[0,False,[],{}])
def test_non_string_sources_are_absent_without_inventing_group_keys(value):
    assert source_key({'original_source':value}) is None


def _row_and_work_names():
    row = {"name": "マル", "name_cn": "全露", "aliases": ["Marudashi"],
           "works": [{"id": "w1", "title": "×××HOLiC", "name_jp": "xxxHOLiC"}]}
    return row, expected_work_names(row)


def test_namesake_from_another_work_is_rejected():
    """《天国大魔境》的マル与《×××HOLiC》的全露同名，但作品证据不匹配。"""
    row, work_names = _row_and_work_names()
    candidate = {"name": {"full": "Maru", "native": "マル", "alternative": ["マル"]},
                 "media": {"nodes": [{"title": {"romaji": "Tengoku Daimakyou"},
                                      "isAdult": False}]}}
    assert candidate_matches(row, candidate, work_names) is False


def test_same_franchise_namesake_is_accepted():
    """对照组：同名且作品证据一致时才判定为同一身份。"""
    row, work_names = _row_and_work_names()
    candidate = {"name": {"full": "Maru", "native": "マル", "alternative": []},
                 "media": {"nodes": [{"title": {"romaji": "xxxHOLiC"},
                                      "isAdult": False}]}}
    assert candidate_matches(row, candidate, work_names) is True
