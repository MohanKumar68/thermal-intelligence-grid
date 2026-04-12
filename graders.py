"""
Task Graders for Thermal Intelligence Grid
Each grader runs a full episode and returns a score strictly in (0, 1).
"""

from typing import Dict, Any
from env.thermal_env import (
    ThermalIntelligenceGrid,
    ThermalAction,
    CRITICAL_TEMP,
    WARNING_TEMP,
    NUM_RACKS,
    MAX_STEPS,
)


def _clamp(score: float) -> float:
    """Strictly enforce score is in open interval (0, 1). Never 0.0 or 1.0."""
    return max(0.0001, min(0.9999, float(score)))


def _safe_round(score: float) -> float:
    """Round to 4dp but re-clamp after to prevent rounding to exact 0 or 1."""
    return _clamp(round(score, 4))


def _pick_coolest_rack(obs) -> int:
    return min(range(NUM_RACKS), key=lambda i: obs.rack_temps[i])


def _pick_action(obs, fan_speed: float) -> ThermalAction:
    wl_id = None
    target_rack = None
    if obs.pending_workloads:
        sorted_wls = sorted(
            obs.pending_workloads,
            key=lambda w: (0 if w["priority"] == "high" else 1, w["power"])
        )
        wl = sorted_wls[0]
        wl_id = wl["id"]
        target_rack = _pick_coolest_rack(obs)

    return ThermalAction(
        workload_id=wl_id,
        target_rack=target_rack,
        fan_speed=fan_speed
    )


# ─────────────────────────────────────────────────────────────
# TASK 1 — Hotspot Prevention
# ─────────────────────────────────────────────────────────────

def grade_hotspot_prevention(agent_fn, seed: int = 42) -> Dict[str, Any]:
    env = ThermalIntelligenceGrid(task="hotspot_prevention", seed=seed)
    obs = env.reset()

    steps_safe = 0
    steps_total = 0
    max_temp_seen = 0.0
    done = False

    while not done:
        action = agent_fn(obs)
        action = ThermalAction(
            workload_id=action.workload_id,
            target_rack=action.target_rack,
            fan_speed=max(0.1, min(0.99, action.fan_speed)),
        )
        obs, reward, done, info = env.step(action)
        steps_total += 1
        max_temp_seen = max(max_temp_seen, info["max_temp"])
        if info["max_temp"] < WARNING_TEMP:
            steps_safe += 1

    # raw_score is in [0, 1] — scale to strictly (0.0001, 0.9999)
    raw_score = steps_safe / max(1, steps_total)
    score = _clamp(raw_score * 0.9998 + 0.0001)

    return {
        "score": _safe_round(score),
        "details": {
            "steps_safe": steps_safe,
            "steps_total": steps_total,
            "max_temp_seen": round(max_temp_seen, 2),
            "warning_threshold": WARNING_TEMP,
            "passed": score > 0.89,
        },
    }


# ─────────────────────────────────────────────────────────────
# TASK 2 — PUE Optimization
# ─────────────────────────────────────────────────────────────

def grade_pue_optimization(agent_fn, seed: int = 42) -> Dict[str, Any]:
    env = ThermalIntelligenceGrid(task="pue_optimization", seed=seed)
    obs = env.reset()

    pue_values = []
    steps_safe = 0
    steps_total = 0
    done = False

    while not done:
        action = agent_fn(obs)
        action = ThermalAction(
            workload_id=action.workload_id,
            target_rack=action.target_rack,
            fan_speed=max(0.1, min(0.99, action.fan_speed)),
        )
        obs, reward, done, info = env.step(action)
        steps_total += 1

        state = env.state()
        cooling_overhead = 0.2 + (obs.fan_speed * 0.4)
        it_power = max(0.01, sum(state["rack_power"]) / NUM_RACKS)
        pue = 1.0 + (cooling_overhead / it_power)
        pue_values.append(pue)

        if info["max_temp"] < WARNING_TEMP:
            steps_safe += 1

    state = env.state()
    total_arrived = max(1, state["total_workloads_arrived"])
    total_placed = state["total_workloads_placed"]
    placement_rate = _clamp(total_placed / total_arrived)

    avg_pue = sum(pue_values) / max(1, len(pue_values))

    # pue_score: clamp away from 0 and 1
    pue_score = _clamp(max(0.0001, 1.0 - (avg_pue - 1.2) / 0.8))
    safety_score = _clamp(steps_safe / max(1, steps_total))

    raw_score = 0.4 * pue_score + 0.4 * placement_rate + 0.2 * safety_score
    score = _clamp(raw_score)

    return {
        "score": _safe_round(score),
        "details": {
            "avg_pue": round(avg_pue, 3),
            "pue_score": round(pue_score, 4),
            "placement_rate": round(float(placement_rate), 4),
            "safety_score": round(float(safety_score), 4),
            "total_placed": total_placed,
            "total_arrived": total_arrived,
            "passed": score > 0.59,
        },
    }


# ─────────────────────────────────────────────────────────────
# TASK 3 — Cascade Recovery
# ─────────────────────────────────────────────────────────────

def grade_cascade_recovery(agent_fn, seed: int = 42) -> Dict[str, Any]:
    env = ThermalIntelligenceGrid(task="cascade_recovery", seed=seed)
    obs = env.reset()

    critical_breach = False
    failure_detected_step = None
    temps_after_failure = []
    pre_failure_arrivals = 0
    pre_failure_placed = 0
    steps_total = 0
    done = False

    while not done:
        action = agent_fn(obs)
        action = ThermalAction(
            workload_id=action.workload_id,
            target_rack=action.target_rack,
            fan_speed=max(0.1, min(0.99, action.fan_speed)),
        )
        obs, reward, done, info = env.step(action)
        steps_total += 1
        state = env.state()

        if obs.cooling_failed and failure_detected_step is None:
            failure_detected_step = steps_total

        if failure_detected_step is not None:
            temps_after_failure.append(info["max_temp"])
            if info["max_temp"] >= CRITICAL_TEMP:
                critical_breach = True
        else:
            pre_failure_arrivals = state["total_workloads_arrived"]
            pre_failure_placed = state["total_workloads_placed"]

    total_arrived = state["total_workloads_arrived"]
    total_placed = state["total_workloads_placed"]
    arrivals_after_failure = total_arrived - pre_failure_arrivals
    placements_after_failure = total_placed - pre_failure_placed
    post_placement_rate = _clamp(placements_after_failure / max(1, arrivals_after_failure))

    # ✅ KEY FIX: No hard 0.0 or 1.0 — use soft values
    survival_score = 0.05 if critical_breach else 0.95

    if temps_after_failure:
        safe_after = sum(1 for t in temps_after_failure if t < WARNING_TEMP)
        recovery_score = _clamp(safe_after / len(temps_after_failure))
    else:
        # failure never happened — edge case, use soft value
        recovery_score = 0.95

    raw_score = (
        0.4 * survival_score +
        0.4 * recovery_score +
        0.2 * post_placement_rate
    )
    score = _clamp(raw_score)

    return {
        "score": _safe_round(score),
        "details": {
            "critical_breach": critical_breach,
            "survival_score": survival_score,
            "recovery_score": round(float(recovery_score), 4),
            "post_placement_rate": round(float(post_placement_rate), 4),
            "failure_at_step": failure_detected_step,
            "steps_after_failure": len(temps_after_failure),
            "passed": score > 0.49,
        },
    }
