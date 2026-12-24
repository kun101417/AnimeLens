from backend.sample_quality import collection_quotas, qualified_characters, support_by_character

def row(cid,split,g):
    return {"character_id": cid, "split":split, "group_id":g}

def test_quality_uses_distinct_train_groups_and_requires_holdouts():
    a=[row("a","train",f"a{i}") for i in range(50)]
    b=[row("b","train","same") for _ in range(100)]
    c=[row("c","train",f"c{i}") for i in range(60)]
    rows=a+b+c+[row("a","val","av"),row("a","test","at"),row("b","val","bv"),row("b","test","bt")]
    assert qualified_characters(support_by_character(rows),50)=={"a"}

def test_budget_prioritizes_minimum_and_avoids_shared_tag():
    def ch(cid,tag):
        return dict(id=cid,danbooru_tag=tag,mapping_work_status="matched")
    chars=[ch("a","a"),ch("b","b"),ch("c","same"),ch("d","same"),ch("e","e")]
    support={cid:{"train":set(range(n))} for cid,n in [("a",49),("b",55),("c",49),("d",49),("e",40)]}
    plan=collection_quotas(chars,support,{"a":70,"b":100,"e":50},budget=30,yield_rate=1)
    assert [r["character_id"] for r in plan]==["a","e"]
    assert sum(r["additional_raw_budget"] for r in plan)<=30
    assert plan[0]["raw_quota"]==73
    assert "a" not in [r["character_id"] for r in collection_quotas(chars,support,{},budget=30,yield_rate=1,attempted={"a":50})]

def test_priority_allows_unique_mapped_series_and_schedules_main_first():
    chars=[
        dict(id="general",danbooru_tag="general",mapping_work_status="matched"),
        dict(id="minor",danbooru_tag="minor",mapping_work_status="matched"),
        dict(id="main",danbooru_tag="main",tag_status="exact_alias_index"),
    ]
    support={cid:{"train":set(range(n))} for cid,n in [("general",49),("minor",49),("main",0)]}
    plan=collection_quotas(chars,support,{},budget=60,yield_rate=1,
                           priority_ids={"main","minor"},priority_main_ids={"main"})
    assert [r["character_id"] for r in plan][:2]==["main","minor"]

def test_priority_series_names_exclude_unrelated_works():
    from scripts.priority_series import series_for
    assert series_for(["剧场版 Fate/Grand Order 神圣圆桌领域卡美洛"])==["型月系列"]
    assert series_for(["机动战士高达 水星的魔女"])==["高达系列"]
    assert series_for(["伤物语〈Ⅰ 铁血篇〉"])==["物语系列"]
    assert series_for(["海月姬","Bayonetta: Bloody Fate","NEKOPARA"])==[]
