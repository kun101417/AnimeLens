"""Incremental transfer of a pretrained CCIP classification head.

Pure function; no torch, no checkpoint I/O, no prior test evaluation.
The CLI caller validates the previous feature model and source path.

NOTE: this module only constructs a warm-started head. It makes no claim
of faster convergence; any such claim requires an experiment.
"""

from __future__ import annotations

import numpy as np

__all__ = ["transfer_head"]

_KEYS = ("w1", "b1", "w2", "b2")


def _as_f32(x, name):
    a = np.asarray(x, dtype=np.float32)
    if a.size and not np.all(np.isfinite(a)):
        raise ValueError(f"{name} contains non-finite values")
    return np.array(a, dtype=np.float32, copy=True)


def transfer_head(previous, labels, mean, std, initialized):
    """Transfer previous head to new normalization/classes.

    Returns (params, summary). params has w1,b1,w2,b2 float32 copies.
    """
    # --- previous head validation -------------------------------------
    if not isinstance(previous, dict):
        raise ValueError("previous must be a dict")
    for k in _KEYS + ("mean", "std", "labels"):
        if k not in previous:
            raise ValueError(f"previous missing key {k!r}")

    old_mean = _as_f32(previous["mean"], "previous.mean")
    old_std = _as_f32(previous["std"], "previous.std")
    if old_mean.ndim != 1 or old_std.shape != old_mean.shape:
        raise ValueError("previous mean/std must be 1-D with equal shapes")
    if np.any(old_std <= np.float32(0)):
        raise ValueError("previous std must be strictly positive")

    old_labels = [str(c) for c in np.asarray(previous["labels"]).ravel().tolist()]
    if len(set(old_labels)) != len(old_labels):
        raise ValueError("previous labels must be unique")
    if len(old_labels) == 0:
        raise ValueError("previous labels must be non-empty")

    w1 = _as_f32(previous["w1"], "previous.w1")
    b1 = _as_f32(previous["b1"], "previous.b1")
    w2 = _as_f32(previous["w2"], "previous.w2")
    b2 = _as_f32(previous["b2"], "previous.b2")

    d = old_mean.shape[0]
    if w1.ndim != 2 or w1.shape[0] != d:
        raise ValueError("previous.w1 must be (feature_dim, hidden)")
    h = w1.shape[1]
    if b1.shape != (h,):
        raise ValueError("previous.b1 shape mismatch")
    if w2.ndim != 2 or w2.shape[0] != h or w2.shape[1] != len(old_labels):
        raise ValueError("previous.w2 must be (hidden, n_old_classes)")
    if b2.shape != (len(old_labels),):
        raise ValueError("previous.b2 shape mismatch")

    # --- new normalization / labels ------------------------------------
    new_mean = _as_f32(mean, "mean")
    new_std = _as_f32(std, "std")
    if new_mean.shape != (d,) or new_std.shape != (d,):
        raise ValueError("new mean/std feature dim mismatch")
    if np.any(new_std <= np.float32(0)):
        raise ValueError("new std must be strictly positive")

    new_labels = [str(c) for c in np.asarray(labels).ravel().tolist()]
    if len(set(new_labels)) != len(new_labels):
        raise ValueError("new labels must be unique")
    if len(new_labels) == 0:
        raise ValueError("new labels must be non-empty")

    # --- initialized (current random) head ------------------------------
    if not isinstance(initialized, dict):
        raise ValueError("initialized must be a dict")
    for k in _KEYS:
        if k not in initialized:
            raise ValueError(f"initialized missing key {k!r}")
    cur = {k: _as_f32(initialized[k], f"initialized.{k}") for k in _KEYS}
    n = len(new_labels)
    if cur["w1"].shape != (d, h):
        raise ValueError("initialized.w1 expected shape (%d, %d)" % (d, h))
    if cur["b1"].shape != (h,):
        raise ValueError("initialized.b1 expected shape (%d,)" % h)
    if cur["w2"].shape != (h, n):
        raise ValueError("initialized.w2 expected shape (%d, %d)" % (h, n))
    if cur["b2"].shape != (n,):
        raise ValueError("initialized.b2 expected shape (%d,)" % n)

    old_set = set(old_labels)
    new_set = set(new_labels)
    shared = [c for c in new_labels if c in old_set]
    if not shared:
        raise ValueError("no shared classes between previous and current labels")

    # --- normalization conversion (train-only statistics) --------------
    # For same normalized backbone vector z, keep hidden activation equal:
    # old: a = w1^T((z-old_mean)/old_std) + b1
    # new: a = w1'^T((z-new_mean)/new_std) + b1'
    scale = new_std / old_std                      # (d,)
    w1_new = scale[:, np.newaxis] * w1
    b1_new = b1 + ((new_mean - old_mean) / old_std) @ w1

    # --- copy shared output columns by CHARACTER STRING ID --------------
    w2_new = cur["w2"].copy()
    b2_new = cur["b2"].copy()
    old_index = {c: i for i, c in enumerate(old_labels)}
    for j, c in enumerate(new_labels):
        if c in old_index:
            i = old_index[c]
            w2_new[:, j] = w2[:, i]
            b2_new[j] = b2[i]

    params = {
        "w1": np.asarray(w1_new, dtype=np.float32),
        "b1": np.asarray(b1_new, dtype=np.float32),
        "w2": w2_new,
        "b2": b2_new,
    }
    if not all(np.isfinite(value).all() for value in params.values()):
        raise ValueError("normalization conversion produced non-finite weights")
    summary = {
        "copied_classes": list(shared),
        "new_classes": [c for c in new_labels if c not in old_set],
        "dropped_classes": [c for c in old_labels if c not in new_set],
        "normalization_adjusted": True,
    }
    return params, summary



def validate_transfer_source(previous_meta, feature_meta, previous_rows, current_rows, model_name):
    """Validate a warm-start source against leakage; raise ValueError, never fall back."""
    if not isinstance(previous_meta, dict) or not isinstance(feature_meta, dict):
        raise ValueError("metas must be dicts")
    if not isinstance(previous_rows, list) or not isinstance(current_rows, list):
        raise ValueError("rows must be lists")

    if previous_meta.get("feature_model") != model_name:
        raise ValueError("previous feature_model mismatch")
    if feature_meta.get("model") != model_name:
        raise ValueError("feature_meta model mismatch")

    prev_sha = previous_meta.get("feature_manifest_sha256")
    cur_sha = feature_meta.get("manifest_sha256")
    if not (isinstance(prev_sha, str) and prev_sha and isinstance(cur_sha, str) and cur_sha):
        raise ValueError("manifest sha256 missing")
    if prev_sha != cur_sha:
        raise ValueError("manifest sha256 mismatch")

    if previous_meta.get("test_used_for_training") is not False:
        raise ValueError("test set was used in previous training")

    allowed = ("train", "val", "test")

    def _check_rows(rows, name):
        for i, r in enumerate(rows):
            if not isinstance(r, dict):
                raise ValueError(f"{name}[{i}] not a dict")
            if r.get("split") not in allowed:
                raise ValueError(f"{name}[{i}] bad split")
            g = r.get("group_id")
            h = r.get("sha256")
            if not (isinstance(g, str) and g):
                raise ValueError(f"{name}[{i}] bad group_id")
            if not (isinstance(h, str) and h):
                raise ValueError(f"{name}[{i}] bad sha256")

    _check_rows(previous_rows, "previous_rows")
    _check_rows(current_rows, "current_rows")

    prev_train = [r for r in previous_rows if r["split"] == "train"]
    train_count = previous_meta.get("train_images")
    if isinstance(train_count, bool) or not isinstance(train_count, int) or train_count < 0:
        raise ValueError("previous_meta.train_images must be a non-bool int")
    if len(prev_train) != train_count:
        raise ValueError("previous train count mismatch")

    total_rows = feature_meta.get("rows")
    if isinstance(total_rows, bool) or not isinstance(total_rows, int) or total_rows != len(previous_rows):
        raise ValueError("feature_meta.rows mismatch")

    classes = previous_meta.get("classes")
    if isinstance(classes, bool) or not isinstance(classes, int) or classes <= 0:
        raise ValueError("previous_meta.classes must be a positive integer")

    unique_ids = set()
    for row in prev_train:
        if not isinstance(row, dict):
            raise ValueError("each previous train row must be a dict")
        cid = row.get("character_id")
        if not isinstance(cid, str) or not cid:
            raise ValueError("each previous train row requires a nonempty string character_id")
        unique_ids.add(cid)

    if len(unique_ids) != classes:
        raise ValueError(
            f"unique train character_id count ({len(unique_ids)}) != classes ({classes})"
        )

    cur_train = [r for r in current_rows if r["split"] == "train"]
    if not cur_train:
        raise ValueError("current split has no train rows")

    holdout = [r for r in current_rows if r["split"] in ("val", "test")]
    prev_groups = {r["group_id"] for r in prev_train}
    prev_hashes = {r["sha256"] for r in prev_train}
    cur_groups = {r["group_id"] for r in holdout}
    cur_hashes = {r["sha256"] for r in holdout}
    if prev_groups & cur_groups:
        raise ValueError("previous train group_ids appear in current val/test (leakage)")
    if prev_hashes & cur_hashes:
        raise ValueError("previous train sha256 appears in current val/test (leakage)")

    return {
        "source_manifest_sha256": prev_sha,
        "prior_train_images": train_count,
        "checked_holdout_images": len(holdout),
        "no_holdout_overlap": True,
    }
