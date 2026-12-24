"""Multi-person crop isolation and identity resolution for AnimeLens.

Based on WorkBuddy GLM-5.4 collaboration delivery (`data/collaboration/multi_person_glm.md`),
reviewed and hardened for RGB safety, multi-neighbor mask accumulation, and vision.py schema.
"""

from __future__ import annotations

from typing import Any, Dict, List, Sequence, Tuple

import numpy as np
from PIL import Image, ImageFilter

_HEAD_FRAC = 0.30          # top fraction of the box treated as head zone
_HEAD_GUARD = 0.14         # horizontal guard margin around head zone
_BLUR_RADIUS = 10
_NEUTRAL = (235, 235, 235)
_UPPER_FRAC = 0.48         # upper-body crop keeps top 48% of the box


def is_multi_person(regions: Sequence[Dict[str, Any]]) -> bool:
    """True when two or more person regions are detected."""
    return len(regions) >= 2


def _box(r: Dict[str, Any], img_w: int, img_h: int) -> Tuple[int, int, int, int]:
    x1, y1, x2, y2 = (int(round(v)) for v in r["box"])
    x1 = max(0, min(img_w - 1, x1))
    y1 = max(0, min(img_h - 1, y1))
    x2 = max(x1 + 1, min(img_w, x2))
    y2 = max(y1 + 1, min(img_h, y2))
    return (x1, y1, x2, y2)


def _intersection(a: Tuple[int, int, int, int], b: Tuple[int, int, int, int]) -> Tuple[int, int, int, int] | None:
    x1, y1 = max(a[0], b[0]), max(a[1], b[1])
    x2, y2 = min(a[2], b[2]), min(a[3], b[3])
    return (x1, y1, x2, y2) if x2 > x1 and y2 > y1 else None


def _overlap_ratio(a: Tuple[int, int, int, int], b: Tuple[int, int, int, int]) -> float:
    inter = _intersection(a, b)
    if inter is None:
        return 0.0
    area_i = (inter[2] - inter[0]) * (inter[3] - inter[1])
    area_a = (a[2] - a[0]) * (a[3] - a[1])
    return area_i / max(area_a, 1)


def _suppress_overlaps(rgb: Image.Image, box_i: Tuple[int, int, int, int], others: Sequence[Tuple[int, int, int, int]]) -> Image.Image:
    """Softly suppress pixels inside box_i that overlap neighbouring boxes while
    protecting target box_i's upper-centre head zone."""
    x1, y1, x2, y2 = box_i
    crop = rgb.crop(box_i)
    w, h = crop.size
    m = np.zeros((h, w), dtype=np.uint8)
    has_overlap = False
    for bj in others:
        if _overlap_ratio(box_i, bj) <= 0.02:
            continue
        inter = _intersection(box_i, bj)
        if inter is None:
            continue
        ix1, iy1 = max(0, inter[0] - x1), max(0, inter[1] - y1)
        ix2, iy2 = min(w, inter[2] - x1), min(h, inter[3] - y1)
        if ix2 > ix1 and iy2 > iy1:
            m[iy1:iy2, ix1:ix2] = 255
            has_overlap = True
    if not has_overlap:
        return crop

    # Protect target's own upper-centre head zone
    hx1 = int(w * (_HEAD_GUARD * 0.5))
    hx2 = int(w * (1.0 - _HEAD_GUARD * 0.5))
    m[: int(h * _HEAD_FRAC), hx1:hx2] = 0

    mask = Image.fromarray(m, mode="L").filter(ImageFilter.GaussianBlur(6))
    neutral = Image.new("RGB", crop.size, _NEUTRAL)
    softened = Image.blend(crop, neutral, 0.55).filter(ImageFilter.GaussianBlur(_BLUR_RADIUS))
    return Image.composite(softened, crop, mask)


def build_isolated_crops(image: Image.Image, regions: Sequence[Dict[str, Any]]) -> List[List[Image.Image]]:
    """Return 1-3 isolated RGB crops per detected region.

    For single-person scenes (<= 1 region), returns the standard single full crop
    to preserve exact single-person calibrated behaviour.
    """
    rgb = image.convert("RGB")
    img_w, img_h = rgb.size
    boxes = [_box(r, img_w, img_h) for r in regions]
    if not is_multi_person(regions):
        return [[rgb.crop(b)] for b in boxes]

    out: List[List[Image.Image]] = []
    for i, bi in enumerate(boxes):
        others = [bj for j, bj in enumerate(boxes) if j != i]
        crops: List[Image.Image] = []
        raw_crop = rgb.crop(bi)
        overlap = max((_overlap_ratio(bi, bj) for bj in others), default=0.0)
        if overlap > 0.02:
            crops.append(_suppress_overlaps(rgb, bi, others))
        crops.append(raw_crop)

        w, h = bi[2] - bi[0], bi[3] - bi[1]
        if overlap > 0.05 or h / max(w, 1) > 1.85:
            # Upper-body crop trimmed away from horizontal overlap side
            tx1, tx2 = bi[0], bi[2]
            for bj in others:
                inter = _intersection(bi, bj)
                if inter is None:
                    continue
                if inter[0] - bi[0] < bi[2] - inter[2]:  # neighbour overlaps left side
                    tx1 = max(tx1, int(bi[0] + w * 0.22))
                else:                                    # neighbour overlaps right side
                    tx2 = min(tx2, int(bi[2] - w * 0.22))
            ty2 = min(bi[3], bi[1] + max(int(h * _UPPER_FRAC), int(w * 1.25)))
            if tx2 - tx1 >= 16 and ty2 - bi[1] >= 16:
                crops.append(rgb.crop((tx1, bi[1], tx2, ty2)))
        out.append(crops[:3])
    return out


def select_best_crop_candidates(
    per_crop_candidates: Sequence[Sequence[Dict[str, Any]]],
    top_k: int = 5,
) -> List[Dict[str, Any]]:
    """Merge candidate lists across isolated crops of one person by minimum distance."""
    best: Dict[str, Dict[str, Any]] = {}
    for cands in per_crop_candidates:
        for c in cands:
            cid = str(c["character_id"])
            if cid not in best or c["distance"] < best[cid]["distance"]:
                best[cid] = dict(c)
    merged = sorted(best.values(), key=lambda c: (c["distance"], str(c["character_id"])))
    return merged[:top_k]


def resolve_duplicate_identities(
    persons: List[Dict[str, Any]],
    threshold: float,
    classifier_threshold: float | None = None,
) -> List[Dict[str, Any]]:
    """Resolve duplicate accepted Top-1 identities across distinct persons in a group shot.

    Only operates on accepted (`not unknown`) persons. Keeps the person with the
    smallest distance; promotes the duplicate person's next-best unused candidate
    only if it still passes the calibrated threshold(s), otherwise marks unknown.
    """
    accepted_indices = [
        idx for idx, p in enumerate(persons)
        if not p.get("unknown") and p.get("candidates")
    ]
    if len(accepted_indices) < 2:
        return persons

    used: Dict[str, int] = {}
    accepted_indices.sort(key=lambda idx: persons[idx]["candidates"][0]["distance"])
    for idx in accepted_indices:
        p = persons[idx]
        cands = p["candidates"]
        top_cid = str(cands[0]["character_id"])
        if top_cid not in used:
            used[top_cid] = idx
            continue

        alt_idx = None
        for ci in range(1, len(cands)):
            cand = cands[ci]
            cid = str(cand["character_id"])
            if cid in used:
                continue
            if cand["distance"] > threshold:
                continue
            if classifier_threshold is not None and cand.get("classifier_score", 0.0) < classifier_threshold:
                continue
            alt_idx = ci
            break

        if alt_idx is not None:
            promoted = cands.pop(alt_idx)
            cands.insert(0, promoted)
            used[str(promoted["character_id"])] = idx
        else:
            p["unknown"] = True
            p["unknown_reason"] = "duplicate_identity"
    return persons


def apply_cooccurrence_rerank(
    persons: List[Dict[str, Any]],
    char_works: Dict[str, set[str]],
    threshold: float,
    bonus: float = 0.012,
    ambiguity_margin: float = 0.01,
    classifier_threshold: float | None = None,
) -> List[Dict[str, Any]]:
    """Use high-confidence anchor characters in a multi-person image to boost
    visually plausible candidates from the same anime work on other persons.

    Strictly bounded:
    - Only activates when >= 2 persons are detected and at least one anchor has
      strong confidence (`not unknown` and `distance <= threshold * 0.70`).
    - Only boosts candidates already in Top-5 with `distance <= threshold + 0.015`.
    - Never penalizes cross-series characters (a strong cross-series match still wins).
    """
    if len(persons) < 2 or not char_works:
        return persons

    anchor_works: set[str] = set()
    anchor_indices: set[int] = set()
    anchor_cutoff = threshold * 0.70
    for idx, p in enumerate(persons):
        cands = p.get("candidates") or []
        if not cands:
            continue
        if not p.get("unknown") and float(cands[0]["distance"]) <= anchor_cutoff:
            cid = str(cands[0]["character_id"])
            wids = char_works.get(cid)
            if wids:
                anchor_works.update(wids)
                anchor_indices.add(idx)

    if not anchor_works:
        return persons

    max_boost_dist = threshold + 0.015
    for idx, p in enumerate(persons):
        if idx in anchor_indices and not p.get("unknown"):
            continue
        cands = p.get("candidates") or []
        if not cands:
            continue
        # Only re-rank if this person is not already a strong anchor
        if not p.get("unknown") and float(cands[0]["distance"]) <= anchor_cutoff:
            continue

        boosted_any = False
        new_cands: List[Dict[str, Any]] = []
        for rank, c in enumerate(cands):
            c_copy = dict(c)
            cid = str(c_copy["character_id"])
            d = float(c_copy["distance"])
            if rank < 5 and d <= max_boost_dist and (char_works.get(cid, set()) & anchor_works):
                c_copy["distance"] = max(0.0, d - bonus)
                c_copy["cooccurrence_boost"] = True
                boosted_any = True
            new_cands.append(c_copy)

        if not boosted_any:
            continue

        new_cands.sort(key=lambda c: (float(c["distance"]), str(c["character_id"])))
        p["candidates"] = new_cands

        # Re-evaluate acceptance for gallery mode (and distance check for classifier mode)
        top0 = new_cands[0]
        d0 = float(top0["distance"])
        if classifier_threshold is None:
            unk = False
            reason = None
            if len(new_cands) > 1:
                gap = float(new_cands[1]["distance"]) - d0
                eff_margin = 0.003 if d0 <= 0.010 else ambiguity_margin
                if gap < eff_margin and not top0.get("cooccurrence_boost"):
                    unk = True
                    reason = "similar_candidates"
                elif gap < min(eff_margin, 0.004):
                    unk = True
                    reason = "similar_candidates"
            if d0 > threshold:
                unk = True
                reason = "distance_exceeded"
            p["unknown"] = unk
            p["unknown_reason"] = reason
        else:
            # Classifier mode: only promote if distance passes and classifier_score is reasonable
            score0 = float(top0.get("classifier_score", 0.0))
            if d0 <= threshold and score0 >= classifier_threshold * 0.75:
                p["unknown"] = False
                p["unknown_reason"] = None

    return persons
