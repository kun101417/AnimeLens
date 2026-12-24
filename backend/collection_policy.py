"""Collection policy helpers. Pure functions, no IO."""


def _positive_int(value, name):
    if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
        raise ValueError(f"{name} must be a positive int")
    return value


def _validate_policy(policy):
    if not isinstance(policy, dict):
        raise ValueError("policy must be a dict")
    return policy


def raw_image_limit(policy):
    """Return validated raw limit, None if no policy. Raises ValueError if invalid."""
    if policy is None:
        return None
    _validate_policy(policy)
    mode = policy.get("completion_mode")
    if mode == "raw_limit":
        return _positive_int(policy.get("raw_limit"), "raw_limit")
    if mode == "usable_target":
        _positive_int(policy.get("usable_target"), "usable_target")
        raw_initial = _positive_int(policy.get("raw_initial"), "raw_initial")
        raw_cap = _positive_int(policy.get("raw_cap"), "raw_cap")
        _positive_int(policy.get("max_phases"), "max_phases")
        if raw_initial > raw_cap:
            raise ValueError("raw_initial must be <= raw_cap")
        if policy.get("role_target") is not None:
            _positive_int(policy.get("role_target"), "role_target")
        return raw_cap
    raise ValueError("completion_mode must be 'raw_limit' or 'usable_target'")


def enforce_goal_policy(config, policy):
    """Copy config and pin limits per policy. Never mutates inputs."""
    cfg = dict(config)
    if policy is None:
        return cfg
    raw_image_limit(policy)  # validate
    if policy.get("completion_mode") == "raw_limit":
        limit = policy["raw_limit"]
        cfg["raw_initial"] = limit
        cfg["raw_cap"] = limit
        cfg["max_phases"] = 1
        cfg["completion_mode"] = "raw_limit"
    else:
        cfg["completion_mode"] = "usable_target"
        cfg["usable_target"] = policy["usable_target"]
        cfg["raw_initial"] = policy["raw_initial"]
        cfg["raw_cap"] = policy["raw_cap"]
        cfg["max_phases"] = policy["max_phases"]
        if policy.get("role_target") is not None:
            cfg["role_target"] = policy["role_target"]
    return cfg
