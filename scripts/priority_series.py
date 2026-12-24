"""Extend priority-series catalog from the existing Bangumi archive, preserving prior IDs."""
import argparse
import hashlib
import json
import re
import sqlite3
import sys
import zipfile
from collections import Counter, defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from backend.config import DATA
from backend.db import all_rows, connect
from backend.jobs import collection_lock
from backend.artifacts import write_json
from backend.sources import normalize
from backend.tag_disambiguation import select_danbooru_wiki
from scripts.import_archive import lines, wiki_names, chinese_name

PATTERNS = {
    "高达系列": re.compile(r"高达|鋼彈|钢弹|ガンダム|gundam", re.I),
    "物语系列": re.compile(
        r"物[語语]系列|〈物語〉|^(?:化|傷|伤|偽|伪|猫|貓|傾|倾|花|囮|鬼|恋|憑|凭|暦|历|終|终|業|业|愚|撫|抚|結|结)物[語语]|続[・· ]*終物語|续[・· ]*终物语|bakemonogatari|kizumonogatari|nisemonogatari|nekomonogatari|monogatari series", re.I),
    "型月系列": re.compile(
        r"\bFate(?:/|Grand\s+Carnival)|(?:^|劇場版|剧场版)\s*Fate\b|フェイト/|空之境界|空の境界|Kara no Kyoukai|真月[谭譚]\s*月[姬姫]|^月[姬姫]$|Tsukihime|魔法使之夜|魔法使いの夜|Mahoutsukai no Yoru|型月|TYPE[- ]MOON|Carnival Phantasm|幻想嘉年华|カーニバル・ファンタズム|氷室の天地|プリズマ.?イリヤ|魔法少女伊莉雅|卫宫家今天的饭|衛宮さんち|Melty Blood|月之珊瑚|月の珊瑚|命运[－-]冠位指定", re.I),
}


def series_for(names):
    return [series for series, pattern in PATTERNS.items()
            if any(pattern.search(name) for name in names if name)]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--apply", action="store_true")
    args = parser.parse_args()
    works = all_rows("works")
    old = {str(c["id"]): c for c in all_rows("characters")}
    existing_subjects = {int(sid) for w in works for sid in
                         [w.get("bangumi_id"), *w.get("franchise_subject_ids", [])] if sid}
    folder = DATA / "bangumi_archive"
    receipt = json.loads((folder / "receipt.json").read_text(encoding="utf-8"))
    archive = folder / receipt["name"]
    if hashlib.file_digest(archive.open("rb"), "sha256").hexdigest() != receipt["digest"].removeprefix("sha256:"):
        raise ValueError("Bangumi archive checksum mismatch")
    selected = {}
    with zipfile.ZipFile(archive) as z:
        for row in lines(z, "subject.jsonlines"):
            if row["id"] in {6811,83929,304642,555522} or row["type"] != 2 or row.get("nsfw") or not row.get("date") or row["date"] > "2026-12-31":
                continue
            names = [row["name"], row.get("name_cn", "")]
            series = series_for(names)
            if series:
                selected[row["id"]] = dict(id=row["id"], name=row["name"], name_cn=row.get("name_cn", ""),
                                            date=row["date"], names=[n for n in names + wiki_names(row.get("infobox", "")) if n],
                                            series=series)
        appearances = defaultdict(dict)
        for row in lines(z, "subject-characters.jsonlines"):
            sid = row["subject_id"]
            if sid not in selected or row["type"] not in {1, 2}:
                continue
            cid = str(row["character_id"])
            title = selected[sid]
            role = "主角" if row["type"] == 1 else "配角"
            previous = appearances[cid].get(sid)
            if not previous or previous["role"] != "主角":
                appearances[cid][sid] = dict(bangumi_id=sid, title=title["name_cn"] or title["name"], role=role)
        people = {}
        for row in lines(z, "character.jsonlines"):
            cid = str(row["id"])
            if cid not in appearances or row.get("role") != 1:
                continue
            current = dict(old.get(cid, {}))
            current.setdefault("attributes", [])
            current.setdefault("danbooru_tag", None)
            current.setdefault("tag_status", "pending")
            current.setdefault("image", f'https://api.bgm.tv/v0/characters/{cid}/image?type=medium')
            known = {a["bangumi_id"]: a for a in current.get("appearances", [])}
            known.update(appearances[cid])
            current.update(id=cid, bangumi_id=row["id"], name=row["name"],
                           name_cn=chinese_name(row.get("infobox", "")) or current.get("name_cn", ""),
                           aliases=list(dict.fromkeys(current.get("aliases", [])+wiki_names(row.get("infobox", "")))), summary=row.get("summary", ""),
                           metadata_source="https://github.com/bangumi/Archive", archive=receipt["name"],
                           character_type="person", appearances=list(known.values()))
            people[cid] = current
    by_subject = defaultdict(list)
    for cid, cast in appearances.items():
        if cid not in people:
            continue
        for sid, value in cast.items():
            by_subject[sid].append((cid, value["role"]))
    new_subjects = [s for s in selected.values() if s["id"] not in existing_subjects and by_subject[s["id"]]]
    print("series archive matches", {series: sum(series in v["series"] for v in selected.values()) for series in PATTERNS}, flush=True)
    print("additional works", len(new_subjects), "new people", len(set(people)-set(old)), flush=True)
    write_json(DATA/"reports"/"priority_series_archive_plan.json",
               {"new_works": new_subjects, "new_character_count": len(set(people)-set(old)), "selected_people": len(people)})
    if not args.apply:
        return
    franchise_path = DATA/"franchise_names.json"
    franchise_names = json.loads(franchise_path.read_text(encoding="utf-8"))
    new_works = []
    new_relations = []
    with collection_lock(), sqlite3.connect(DATA/"danbooru_names.sqlite3") as index:
        def lookup(name):
            return [json.loads(p) for p, in index.execute(
                "SELECT w.payload FROM aliases a JOIN wikis w ON a.title=w.title WHERE a.name=?", (name,))]
        for subject in new_subjects:
            sid = subject["id"]
            wid = f"priority-bgm-{sid}"
            new_works.append(dict(id=wid, title=subject["name_cn"] or subject["name"], year=subject["date"],
                                  source=f"https://bgm.tv/subject/{sid}", bangumi_id=sid, status="synced",
                                  name_jp=subject["name"], match_evidence="priority_series_archive_title",
                                  archive=receipt["name"], archive_sha256=receipt["digest"].removeprefix("sha256:"),
                                  franchise_subject_ids=[sid], character_count=len(by_subject[sid])))
            names = list(subject["names"])
            if any(re.search(r"Fate/Grand Order|Fate/Grand Carnival", title, re.I) for title in names):
                names.append("Fate/Grand Order")
            franchise_names[wid] = list(dict.fromkeys(names))
            new_relations.extend((cid,wid,role) for cid,role in by_subject[sid])
        owners = Counter(c.get("danbooru_tag") for c in old.values() if c.get("danbooru_tag"))
        newly_mapped=0
        for cid, row in people.items():
            if row.get("danbooru_tag"):continue
            expected = {name for sid in appearances[cid] for name in selected[sid]["names"]}
            found,strategy = select_danbooru_wiki([row["name"],row.get("name_cn",""),*row.get("aliases",[])],
                                                  expected,lookup,normalize)
            if found and not owners[found["title"]]:
                owners[found["title"]]+=1
                row.update(danbooru_tag=found["title"],tag_status=strategy,
                           mapping_evidence={"wiki_id":found["id"],"aliases":found.get("other_names",[]),
                                             "method":strategy,"url":"https://danbooru.donmai.us/wiki_pages/"+found["title"]})
                newly_mapped+=1
        # Preserve old rows that have no connection to these series.
        with connect() as db:
            db.executemany("INSERT OR REPLACE INTO characters VALUES (?,?)",
                           [(cid,json.dumps(row,ensure_ascii=False)) for cid,row in people.items()])
            db.executemany("INSERT OR IGNORE INTO works VALUES (?,?)",
                           [(w["id"],json.dumps(w,ensure_ascii=False)) for w in new_works])
            db.executemany("INSERT OR IGNORE INTO relations VALUES (?,?,?)",new_relations)
        write_json(franchise_path,franchise_names)
    priority=[]
    for cid,row in people.items():
        matched=appearances[cid]
        names=sorted({series for sid in matched for series in selected[sid]["series"]})
        priority.append(dict(character_id=cid,name=row.get("name_cn") or row["name"],series=names,
                             main=any(v["role"]=="主角" for v in matched.values()),
                             mapped=bool(row.get("danbooru_tag")),tag=row.get("danbooru_tag"),
                             matched=row.get("mapping_work_status")=="matched"))
    # Conservatively keep the first existing list's linked characters, too.
    previous=DATA/"sample_priority_series.json"
    if previous.exists():
        prior=json.loads(previous.read_text(encoding="utf-8"))["characters"]
        included={row["character_id"] for row in priority}
        priority.extend(x for x in prior if x["character_id"] not in included)
    write_json(previous,{"revision":"gundam-monogatari-type-moon-20261219","series":list(PATTERNS),"characters":priority})
    print("prioritized",len(priority),"newly mapped",newly_mapped,flush=True)
    for series in PATTERNS:
        rows=[r for r in priority if series in r["series"]]
        print(series,len(rows),sum(r["mapped"] for r in rows),flush=True)


if __name__=="__main__":
    main()

