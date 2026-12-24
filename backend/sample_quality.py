"""Count independent TRAIN groups and plan minimum-support image collection."""
from collections import Counter, defaultdict
from math import ceil


# Character labels whose source tag resolves to another franchise.
# Keep original files so that a confirmed remap can be audited and replayed.
IDENTITY_HOLDS = {"178065": "Gundam Lt. Reed was linked to reed_(arknights)"}


def support_by_character(rows):
    support = defaultdict(lambda: defaultdict(set))
    for row in rows:
        cid = str(row["character_id"])
        if cid in IDENTITY_HOLDS:
            continue
        group = row.get("group_id")
        if not group:
            raise ValueError("Quality admission requires prepared group IDs")
        support[cid][row["split"]].add(group)
    return support


def qualified_characters(support, minimum=50):
    if type(minimum) is not int or minimum < 1:
        raise ValueError("minimum must be a positive integer")
    return {
        cid for cid, splits in support.items()
        if len(splits.get("train", ())) >= minimum
        and splits.get("val") and splits.get("test")
    }


def collection_quotas(characters, support, raw_counts, minimum=50, target=100,
                      budget=1000, yield_rate=.60, attempted=None, priority_ids=None, priority_main_ids=None, scope_ids=None):
    """Fill near-ready roles first, then improve qualified roles towards target."""
    if not 0 < yield_rate <= 1 or minimum < 1 or target < minimum or budget < 0:
        raise ValueError("Invalid sample quota parameters")
    # Keep duplicate-tag checks global even when the collection scope is narrow.
    if scope_ids is not None and not isinstance(scope_ids, (set, frozenset)):
        raise TypeError("scope_ids must be a set of character IDs or None")
    priority_ids = set(priority_ids or ())
    priority_main_ids = set(priority_main_ids or ())
    owners = Counter(c.get("danbooru_tag") for c in characters if c.get("danbooru_tag"))
    eligible = [
        c for c in characters
        if str(c["id"]) not in IDENTITY_HOLDS and c.get("danbooru_tag") and (c.get("mapping_work_status") == "matched" or str(c["id"]) in priority_ids)
        and owners[c["danbooru_tag"]] == 1 and c.get("tag_status") != "needs_review"
        and (scope_ids is None or str(c["id"]) in scope_ids)
    ]
    attempted = attempted or {}
    ranked = []
    for position, row in enumerate(eligible):
        cid = str(row["id"])
        n = len(support.get(cid, {}).get("train", ()))
        if n >= target:
            continue
        floor = minimum if n < minimum else target
        if attempted.get(cid, 0) >= floor:
            continue
        # Roles with at least a few verified samples are the most viable first round.
        priority = (cid not in priority_ids, n >= minimum, cid not in priority_main_ids, n < 3, floor - n, position)
        ranked.append((priority, cid, n, floor))
    result = []
    for _, cid, n, floor in sorted(ranked):
        if budget <= 0:
            break
        additional = ceil((floor - n) / yield_rate) + 2
        # Avoid spending the end of a round on roles unlikely to reach the floor.
        if additional > budget:
            continue
        result.append({"character_id": cid, "train_groups": n,
                       "target_train_groups": floor,
                       "raw_quota": raw_counts.get(cid, 0) + additional,
                       "additional_raw_budget": additional})
        budget -= additional
    return result

