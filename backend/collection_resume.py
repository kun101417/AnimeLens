import hashlib
import json


def collection_order_digest(ids):
    payload = json.dumps(["work_round_robin_v2", list(ids)])
    return hashlib.sha256(payload.encode()).hexdigest()


def resume_collection_cursor(cursor, ids, quota, target):
    ids = list(ids)
    if not isinstance(cursor, dict):
        return {}
    new_digest = collection_order_digest(ids)
    old_payload = json.dumps(["work_round_robin_v1", ids, quota, target])
    old_digest = hashlib.sha256(old_payload.encode()).hexdigest()
    if cursor.get("order_digest") in (new_digest, old_digest):
        resumed = dict(cursor)
        resumed["order_digest"] = new_digest
        return resumed
    return {}