def _nonneg_int(value, name):
    if isinstance(value, bool) or not isinstance(value, int) or value < 0:
        raise ValueError("%s must be a non-negative int" % name)
    return value


def _pos_int(value, name):
    if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
        raise ValueError("%s must be a positive int" % name)
    return value


def dataset_goal_status(raw_images, stats, indexed_characters, raw_budget=200000,
                        usable_target=200000, role_target=1000):
    raw_images = _nonneg_int(raw_images, "raw_images")
    indexed_characters = _nonneg_int(indexed_characters, "indexed_characters")
    raw_budget = _nonneg_int(raw_budget, "raw_budget")
    input_images = _nonneg_int(stats.get("input_images", 0), "input_images")
    accepted = _nonneg_int(stats.get("accepted_images", 0), "accepted_images")
    if accepted > input_images:
        raise ValueError("accepted_images cannot exceed input_images")
    usable_target = _pos_int(usable_target, "usable_target")
    role_target = _pos_int(role_target, "role_target")
    pending = max(0, raw_images - input_images)
    usable_met = accepted >= usable_target
    indexed_met = indexed_characters >= role_target
    if accepted == 0:
        estimated_total = None
        estimated_additional = None
        insufficient = None
    else:
        estimated_total = max(input_images, (usable_target * input_images + accepted - 1) // accepted)
        estimated_additional = max(0, estimated_total - max(raw_images, input_images))
        insufficient = not usable_met and estimated_total > raw_budget
    return {
        "raw_images": raw_images,
        "processed_raw_images": input_images,
        "usable_images": accepted,
        "indexed_characters": indexed_characters,
        "raw_budget": raw_budget,
        "usable_target": usable_target,
        "role_target": role_target,
        "pending_raw_images": pending,
        "collection_report_lags_processing": raw_images < input_images,
        "usable_target_met": usable_met,
        "indexed_count_target_met": indexed_met,
        "volume_targets_met": usable_met and indexed_met,
        "usable_progress": min(1.0, accepted / usable_target),
        "estimated_total_raw_images": estimated_total,
        "estimated_additional_raw_images": estimated_additional,
        "raw_budget_may_be_insufficient": insufficient,
        "counts_only": True,
    }
