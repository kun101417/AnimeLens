def _pos_int(v):
    return isinstance(v, int) and not isinstance(v, bool) and v > 0

def run_goal(config, snapshot, launch, save, paused, previous=None):
    for k in ("raw_initial", "raw_cap", "max_phases", "usable_target", "role_target"):
        if not _pos_int(config.get(k)):
            raise ValueError("invalid config: %s" % k)
    initial, cap = config["raw_initial"], config["raw_cap"]
    if cap < initial:
        raise ValueError("raw_cap < raw_initial")
    mode = config.get("completion_mode", "usable_target")
    if mode not in ("usable_target", "raw_limit"):
        raise ValueError("invalid completion_mode")
    if mode == "raw_limit" and initial != cap:
        raise ValueError("raw_limit requires raw_initial == raw_cap")
    settings = {k: config[k] for k in ("raw_initial", "raw_cap", "usable_target", "role_target")}
    if mode == "raw_limit":
        settings["completion_mode"] = mode
    phase = 0
    budget = initial
    last_goals = None
    if isinstance(previous, dict) and previous.get("settings") == settings:
        pb, pp = previous.get("raw_budget"), previous.get("phase_index")
        if not (_pos_int(pb) and initial <= pb <= cap and isinstance(pp, int)
                and not isinstance(pp, bool) and pp >= 0):
            raise ValueError("invalid previous state: raw_budget/phase_index")
        budget, phase = pb, pp
        if isinstance(previous.get("goals"), dict):
            last_goals = previous["goals"]
    def record(state, goals=None, **extra):
        rec = {"state": state, "phase_index": phase, "raw_budget": budget,
               "settings": dict(settings), "counts_only": True,
               "goals": goals if goals is not None else last_goals}
        if mode == "raw_limit":
            rec["completion_mode"] = mode
        rec.update(extra)
        save(rec)
    while True:
        if paused():
            record("paused")
            return 130
        if phase >= config["max_phases"]:
            record("needs_data", last_goals, reason="phase_limit")
            return 2
        record("running")
        code = launch(budget)
        if code == 130 or paused():
            record("paused")
            return 130
        if code != 0:
            record("failed", child_exit_code=code)
            return code
        s = snapshot(budget)
        goals = {k: s.get(k) for k in ("raw_images", "usable_images", "usable_target_met",
                "indexed_count_target_met", "volume_targets_met", "estimated_total_raw_images")}
        last_goals = goals
        if mode == "raw_limit":
            if s.get("raw_images", 0) >= budget:
                record("raw_limit_complete", goals, reason="user_raw_limit")
                return 0
            record("needs_data", goals, reason="available_images_below_budget")
            return 2
        if s.get("volume_targets_met"):
            record("volume_complete", goals)
            return 0
        if s.get("raw_images", 0) < budget:
            record("needs_data", goals, reason="available_images_below_budget")
            return 2
        if s.get("usable_target_met") and not s.get("indexed_count_target_met"):
            record("needs_data", goals, reason="indexed_count_shortage")
            return 2
        est = s.get("estimated_total_raw_images")
        if not s.get("usable_images") or est is None:
            record("needs_data", goals, reason="no_usable_estimate")
            return 2
        new_budget = min(cap, max(budget + 1000, (est * 102 + 99) // 100))
        if new_budget <= budget:
            record("needs_data", goals, reason="raw_cap_reached")
            return 2
        phase += 1
        budget = new_budget
        record("pending", goals)
