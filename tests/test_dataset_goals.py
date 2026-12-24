import copy
import json

import pytest

from backend.dataset_goals import dataset_goal_status


def test_estimate_uses_input_snapshot_not_raw():
    r = dataset_goal_status(500000, {"input_images": 1000, "accepted_images": 500}, 10)
    assert r["estimated_total_raw_images"] == (200000 * 1000 + 500 - 1) // 500
    assert r["estimated_additional_raw_images"] == 0
    json.dumps(r, allow_nan=False)


def test_large_integer_estimate_no_float_rounding():
    input_images = 2 ** 60 + 1
    stats = {"input_images": input_images, "accepted_images": 7}
    r = dataset_goal_status(input_images, stats, 0, usable_target=11)
    assert r["estimated_total_raw_images"] == max(input_images, (11 * input_images + 6) // 7)
    json.dumps(r, allow_nan=False)


def test_cold_start_none():
    r = dataset_goal_status(1000, {"input_images": 50, "accepted_images": 0}, 0)
    assert r["estimated_total_raw_images"] is None
    assert r["estimated_additional_raw_images"] is None
    assert r["raw_budget_may_be_insufficient"] is None
    assert r["usable_progress"] == 0.0
    json.dumps(r, allow_nan=False)


def test_volume_targets():
    r = dataset_goal_status(300, {"input_images": 200000, "accepted_images": 200000}, 999,
                            usable_target=200000, role_target=1000)
    assert r["usable_target_met"] and not r["indexed_count_target_met"]
    assert not r["volume_targets_met"] and r["counts_only"] is True
    r2 = dataset_goal_status(300, {"input_images": 200, "accepted_images": 50}, 1000,
                             usable_target=40, role_target=1000)
    assert r2["volume_targets_met"] and r2["usable_progress"] == 1.0
    json.dumps(r2, allow_nan=False)


@pytest.mark.parametrize("kwargs", [
    {"raw_images": -1}, {"raw_images": True}, {"raw_images": 1.5},
    {"indexed_characters": True}, {"raw_budget": -5},
    {"usable_target": 0}, {"role_target": False},
])
def test_invalid_counts(kwargs):
    args = dict(raw_images=1, stats={}, indexed_characters=0)
    args.update(kwargs)
    with pytest.raises(ValueError):
        dataset_goal_status(**args)


@pytest.mark.parametrize("stats", [
    {"input_images": -1}, {"accepted_images": True},
    {"input_images": 10, "accepted_images": 11},
    {"input_images": 200, "accepted_images": 200000},
])
def test_invalid_stats(stats):
    with pytest.raises(ValueError):
        dataset_goal_status(1, stats, 0)


def test_lags_processing():
    r = dataset_goal_status(5, {"input_images": 100, "accepted_images": 80}, 0)
    assert r["collection_report_lags_processing"] is True
    assert r["pending_raw_images"] == 0
    json.dumps(r, allow_nan=False)


def test_budget_insufficient_and_inputs_untouched():
    stats = {"input_images": 100, "accepted_images": 10}
    snap = copy.deepcopy(stats)
    r = dataset_goal_status(100, stats, 0, raw_budget=1000, usable_target=2000)
    assert r["raw_budget_may_be_insufficient"] is True
    assert r["estimated_total_raw_images"] == 20000
    assert r["estimated_additional_raw_images"] == 19900
    assert stats == snap
    json.dumps(r, allow_nan=False)
