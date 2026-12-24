"""Resume quality-first collection and publish a minimum-support recognition gallery."""
import argparse
import csv
import hashlib
import json
import os
import subprocess
import sys
import time
import uuid
from collections import Counter
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from backend.artifacts import new_snapshot, publish_snapshot, snapshot_folder, write_json
from backend.collection_policy import raw_image_limit
from backend.config import DATA, ROOT, CCIP_MODEL
from backend.curriculum import scoped_character_order
from backend.db import all_rows
from backend.jobs import check_pause, writer_lock
from backend.sample_quality import IDENTITY_HOLDS, collection_quotas, qualified_characters, support_by_character

POLICY = DATA / "sample_quality_policy.json"
STATUS = DATA / "sample_quality_status.json"
PLAN = DATA / "sample_quality_plan.json"
ATTEMPTED = DATA / "sample_quality_attempted.json"
ATTEMPT_REVISION = DATA / "sample_quality_attempted_revision.json"
REPORT = DATA / "reports" / "sample_quality.json"


def load_json(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def rows_from(path):
    with path.open(encoding="utf-8") as stream:
        return [json.loads(line) for line in stream if line.strip()]


def raw_counts():
    counts = Counter()
    with (DATA / "manifest.jsonl").open(encoding="utf-8") as stream:
        for line in stream:
            if not line.strip():
                continue
            row = json.loads(line)
            counts[str(row["character_id"])] += 1
    return counts


def status(stage, cap, **extra):
    value = {"pid": os.getpid(), "stage": stage, "state": "running",
             "target_images": cap, "updated_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), **extra}
    write_json(STATUS, value)
    write_json(DATA / "job_status.json", value)
    print(json.dumps(value, ensure_ascii=False), flush=True)


def run(script, *args):
    check_pause()
    environment = dict(os.environ, ANIMELENS_PIPELINE_PID=str(os.getpid()))
    subprocess.run([sys.executable, "-u", str(ROOT / "scripts" / script), *map(str, args)],
                   cwd=ROOT, env=environment, check=True)


def audit(rows, counts, characters, policy, cap):
    support = support_by_character(rows)
    minimum = policy["min_train_groups"]
    target = policy["target_train_groups"]
    qualified = qualified_characters(support, minimum)
    result = {
        "raw_images": sum(counts.values()), "raw_cap": cap, "catalog_characters": len(characters),
        "valid_images": len(rows), "qualified_characters": len(qualified),
        "target_characters": sum(len(support[cid]["train"]) >= target for cid in qualified),
        "min_train_groups": minimum, "target_train_groups": target,
        "qualified_train_groups": sum(len(support[cid]["train"]) for cid in qualified),
        "policy": "only qualified characters enter image recognition; catalog remains searchable",
        "counts_from_prepared_dataset": True,
    }
    priority_path=DATA/"sample_priority_series.json"
    if priority_path.exists():
        series_rows=load_json(priority_path)["characters"]
        catalog={str(c["id"]):c for c in characters}
        series_summary={}
        for series in load_json(priority_path)["series"]:
            ids={str(r["character_id"]) for r in series_rows if series in r["series"]}
            series_summary[series]={"catalog_characters":len(ids),
                "mapped_characters":sum(bool(catalog.get(cid,{}).get("danbooru_tag")) for cid in ids),
                "qualified_characters":len(ids & qualified),
                "at_target":sum(len(support[cid]["train"]) >= target for cid in ids & qualified)}
        result["priority_series"]=series_summary
    write_json(REPORT, result)
    path = REPORT.with_suffix(".csv")
    temporary=path.with_name(path.name+"."+uuid.uuid4().hex+".tmp")
    with temporary.open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(["character_id", "name", "tag", "raw_images", "train_groups",
                         "val_groups", "test_groups", "qualified", "target_reached"])
        for character in characters:
            cid = str(character["id"])
            train, val, test = (len(support.get(cid, {}).get(s, ())) for s in ("train", "val", "test"))
            writer.writerow([cid, character.get("name_cn") or character.get("name"), character.get("danbooru_tag"),
                             counts[cid], train, val, test, cid in qualified, cid in qualified and train >= target])
    os.replace(temporary,path)
    print(json.dumps(result, ensure_ascii=False), flush=True)
    return support, result


def select_snapshot(source, policy):
    """Reuse frozen embeddings while keeping whole source groups in original splits."""
    source_meta = load_json(source / "meta.json")
    if source_meta.get("model") != CCIP_MODEL:
        raise ValueError("Unexpected feature model")
    records = load_json(source / "records.json")
    if source_meta["rows"] != len(records):
        raise ValueError("Incomplete feature records")
    support = support_by_character(records)
    admitted = qualified_characters(support, policy["min_train_groups"])
    if len(admitted) < 2:
        raise ValueError("Insufficient qualified characters")
    indices = []
    seen = set()
    for index, row in enumerate(records):
        if str(row["character_id"]) not in admitted:
            continue
        group = row["group_id"]
        if group in seen:
            continue
        seen.add(group)
        indices.append(index)
    chosen = [records[i] for i in indices]
    selected_support = support_by_character(chosen)
    assert qualified_characters(selected_support, policy["min_train_groups"]) == admitted
    train_counts = [len(selected_support[cid]["train"]) for cid in admitted]
    vectors = np.load(source / "vectors.npy", mmap_mode="r", allow_pickle=False)
    if len(vectors) < len(records):
        raise ValueError("Feature matrix is incomplete")
    folder = new_snapshot("features")
    output = np.lib.format.open_memmap(folder / "vectors.npy", mode="w+", dtype="float32",
                                       shape=(len(indices), vectors.shape[1]))
    for start in range(0, len(indices), 1024):
        check_pause()
        chunk = indices[start:start+1024]
        output[start:start+len(chunk)] = vectors[chunk]
    output.flush()
    del output, vectors
    record_payload = json.dumps(chosen, ensure_ascii=False, separators=(",", ":")).encode("utf-8")
    (folder / "records.json").write_bytes(record_payload)
    quality = {
        "min_train_groups": policy["min_train_groups"],
        "target_train_groups": policy["target_train_groups"],
        "admitted_characters": len(admitted),
        "min_actual_train_groups": min(train_counts),
        "target_reached_characters": sum(n >= policy["target_train_groups"] for n in train_counts),
        "one_image_per_group": True,
        "requires_validation_and_test": True,
        "source_gallery_policy": "quality_first",
        "identity_holds":sorted(IDENTITY_HOLDS),
        "source_feature_manifest_sha256": source_meta["manifest_sha256"],
    }
    meta = dict(source_meta, rows=len(chosen),
                manifest_sha256=hashlib.sha256(record_payload).hexdigest(),
                sample_quality=quality, transfer_strategy="frozen_pretrained_backbone_quality_subset")
    write_json(folder / "meta.json", meta)
    publish_snapshot("features", folder)
    return quality


def publish(source, policy, cap, raw):
    status("quality_select_features", cap, images=raw)
    quality = select_snapshot(source, policy)
    status("quality_train_gpu", cap, images=raw, sample_quality=quality)
    run("train_gpu.py", "--epochs", policy["epochs"], "--hidden", 256,
        "--learning-rate", .0005, "--cosine-lr")
    status("quality_build_and_validate", cap, images=raw, sample_quality=quality)
    run("build_index.py")
    run("evaluate.py", "--split", "val", "--calibrate", "--stratified-per-character", 3)
    run("evaluate.py", "--split", "test", "--stratified-per-character", 3)
    run("evaluate.py", "--split", "test", "--method", "classifier", "--stratified-per-character", 3)
    run("coverage_report.py")
    pointer = load_json(DATA / "gallery" / "current.json")
    gallery = load_json(DATA / "gallery" / pointer["version"] / "meta.json")
    if gallery["sample_quality"]["min_actual_train_groups"] < policy["min_train_groups"]:
        raise RuntimeError("Published gallery violates minimum support")
    status("quality_gallery_ready", cap, images=raw, gallery_version=pointer["version"],
           sample_quality=quality)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--audit-only", action="store_true")
    parser.add_argument("--publish-only", action="store_true")
    parser.add_argument("--batch-raw", type=int, default=20000)
    args = parser.parse_args()
    policy = load_json(POLICY)
    cap = raw_image_limit(load_json(DATA / "collection_policy.json"))
    with writer_lock("pipeline"):
        counts = raw_counts()
        rows = rows_from(DATA / "splits.jsonl")
        characters = scoped_character_order(all_rows("characters"))
        priority_file=DATA/"sample_priority_series.json"
        priorities=load_json(priority_file)["characters"] if priority_file.exists() else []
        selected_series=policy.get("collection_series")
        if selected_series is not None:
            priorities=[r for r in priorities if set(r["series"]).intersection(selected_series)]
            if not priorities:
                raise ValueError("Empty series scope - no collection permitted")
        priority_ids={str(r["character_id"]) for r in priorities}
        scope_ids=priority_ids if selected_series is not None else None
        # Existing round-robin ordering remains within each priority group.
        main_ids={str(r["character_id"]) for r in priorities if r.get("main")}
        characters.sort(key=lambda row:(str(row["id"]) not in priority_ids,str(row["id"]) not in main_ids))
        support, report = audit(rows, counts, characters, policy, cap)
        if args.audit_only:
            return
        del rows
        try:
            gallery_pointer = load_json(DATA / "gallery" / "current.json")
            gallery_meta = load_json(DATA / "gallery" / gallery_pointer["version"] / "meta.json")
            current_source = snapshot_folder("features", gallery_meta["feature_version"])
            if not gallery_meta.get("sample_quality") or set(IDENTITY_HOLDS).difference(gallery_meta["sample_quality"].get("identity_holds", [])):
                publish(current_source, policy, cap, sum(counts.values()))
            elif not str(gallery_meta.get("threshold_origin", "")).startswith("validation_"):
                status("quality_resume_validation", cap, images=sum(counts.values()))
                run("evaluate.py", "--split", "val", "--calibrate", "--stratified-per-character", 3)
                run("evaluate.py", "--split", "test", "--stratified-per-character", 3)
                run("evaluate.py", "--split", "test", "--method", "classifier", "--stratified-per-character", 3)
                run("coverage_report.py")
            if args.publish_only:
                status("quality_gallery_ready", cap, images=sum(counts.values()), state="completed")
                return
            # Recover images added before an interrupted cleaning or publication.
            published = load_json(DATA / "gallery" / "current.json")
            published_meta = load_json(DATA / "gallery" / published["version"] / "meta.json")
            pending = sum(counts.values()) > published_meta.get("source_images", 0)
            if pending and scope_ids is None:
                status("quality_recover_pending_data", cap, images=sum(counts.values()))
                run("prepare_dataset.py")
                rows = rows_from(DATA / "splits.jsonl")
                support, report = audit(rows, counts, characters, policy, cap)
                del rows
                run("extract_features.py", "--batch-size", 8)
                publish(snapshot_folder("features"), policy, cap, sum(counts.values()))
            attempted = load_json(ATTEMPTED) if ATTEMPTED.exists() else {}
            sources=DATA/"priority_series_sources.json"
            source_revision=load_json(sources)["revision"] if sources.exists() else None
            previous_revision=load_json(ATTEMPT_REVISION).get("revision") if ATTEMPT_REVISION.exists() else None
            if source_revision and previous_revision!=source_revision:
                # Improved identity evidence makes one additional pass worthwhile.
                for cid in priority_ids:attempted.pop(cid,None)
                write_json(ATTEMPTED,attempted)
                write_json(ATTEMPT_REVISION,{"revision":source_revision})
            exhausted_dan=set()
            if scope_ids is not None:
                # Revisit matched tags once with deep pagination, then keep resumable attempts.
                progress=DATA/"series_pass.json"
                if not progress.exists() or load_json(progress).get("revision")!=policy["scope_revision"]:
                    matched={str(c["id"]) for c in characters if c.get("mapping_work_status")=="matched"}
                    exhausted_dan=set(attempted) & priority_ids & matched
                    for cid in exhausted_dan:
                        attempted.pop(cid,None)
                    write_json(ATTEMPTED,attempted)
                    write_json(progress,{"revision":policy["scope_revision"],"exhausted":sorted(exhausted_dan)})
                exhausted_dan=set(load_json(progress).get("exhausted",[]))
                write_json(PLAN,{"raw_at_start":sum(counts.values()),"raw_cap":cap,"quotas":[],"series":selected_series})
            while sum(counts.values()) < cap:
                check_pause()
                quotas = collection_quotas(characters, support, counts,
                                          policy["min_train_groups"], policy["target_train_groups"],
                                          min(args.batch_raw, cap - sum(counts.values())), attempted=attempted, priority_ids=priority_ids, priority_main_ids=main_ids, scope_ids=scope_ids)
                if not quotas:
                    break
                if scope_ids is not None and any(q["character_id"] not in scope_ids for q in quotas):
                    raise RuntimeError("Out-of-scope plan")
                # Priority series are handled before any regular roles in a round.
                focused=[q for q in quotas if q["character_id"] in priority_ids]
                if focused:
                    quotas=focused
                raw = sum(counts.values())
                write_json(PLAN, {"raw_at_start": raw, "raw_cap": cap, "quotas": quotas, "series":selected_series})
                status("quality_collect", cap, images=raw, planned_characters=len(quotas),
                       planned_new_raw=sum(q["additional_raw_budget"] for q in quotas))
                stop_at=min(cap, raw + sum(q["additional_raw_budget"] for q in quotas))
                # Previous passes exhausted Danbooru. First complete the paginated solo source.
                if scope_ids is not None and all(q["character_id"] in exhausted_dan for q in quotas):
                    run("collect_safebooru.py","--quota-file",PLAN,"--max-images",stop_at,
                        "--workers",4,"--api-interval",1.05,"--batch-size",8,"--max-transport-errors",8)
                else:
                    run("collect.py", "--quota-file", PLAN, "--max-images",stop_at,
                        "--max-pages", 12, "--download-workers", 4)
                previous_counts=counts
                counts = raw_counts()
                for quota in quotas:
                    cid=quota["character_id"]
                    # If actual source growth reached the requested raw quota,
                    # allow another quality-driven pass after cleaning.
                    if counts[cid]<=previous_counts[cid] or counts[cid]<quota["raw_quota"]:
                        attempted[cid]=quota["target_train_groups"]
                write_json(ATTEMPTED,attempted)
                if sum(counts.values()) == raw:
                    continue
                pending=False
                status("quality_clean", cap, images=sum(counts.values()))
                run("prepare_dataset.py")
                rows = rows_from(DATA / "splits.jsonl")
                support, report = audit(rows, counts, characters, policy, cap)
                del rows
                status("quality_extract", cap, images=sum(counts.values()))
                run("extract_features.py", "--batch-size", 8)
                publish(snapshot_folder("features"), policy, cap, sum(counts.values()))
            if pending and scope_ids is not None:
                status("quality_clean",cap,images=sum(counts.values()))
                run("prepare_dataset.py")
                rows=rows_from(DATA/"splits.jsonl")
                audit(rows,counts,characters,policy,cap)
                del rows
                status("quality_extract",cap,images=sum(counts.values()))
                run("extract_features.py","--batch-size",8)
                publish(snapshot_folder("features"),policy,cap,sum(counts.values()))
            status("quality_rounds_finished", cap, images=sum(counts.values()), state="completed", series=selected_series,
                   reason="raw_cap_reached" if sum(counts.values()) >= cap else "eligible_source_passes_exhausted")
        except BaseException as exc:
            status("quality_upgrade_interrupted", cap, images=sum(counts.values()),
                   state="paused" if isinstance(exc, (InterruptedError, KeyboardInterrupt)) or (DATA/"STOP_REQUESTED").exists() else "failed",
                   error_type=type(exc).__name__, error=str(exc)[:400])
            raise


if __name__ == "__main__":
    main()

