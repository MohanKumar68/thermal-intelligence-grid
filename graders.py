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
)

# ✅ STRICT SAFE RANGE FUNCTION
def clamp_score(score: float) -> float:
    """Ensure score is strictly between 0 and 1 (exclusive)."""
    return max(0.0001, min(0.9999, float(score)))


def _round_score(score: float) -> float:
    """Round but ensure we never hit exact 0.0 or 1.0."""
    rounded = round(score, 4)
    return clamp_score(rounded)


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


# ─────────────────────────────────────────────
# TASK 1 — Hotspot Prevention
# ─────────────────────────────────────────────

def grade_hotspot_prevention(agent_fn, seed: int = 42) -> Dict[str, Any]:
    env = ThermalIntelligenceGrid(task="hotspot_prevention", seed=seed)
    obs = env.reset()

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

        if info["max_temp"] < WARNING_TEMP:
            steps_safe += 1

    raw_score = steps_safe / max(1, steps_total)

    # Scale to (0.0001, 0.9999) — never touches 0 or 1
    score = clamp_score(raw_score * 0.9998 + 0.0001)

    return {
        "score": _round_score(score),
        "details": {
            "steps_safe": steps_safe,
            "steps_total": steps_total,
            "passed": score > 0.89,
        },
    }


# ─────────────────────────────────────────────
# TASK 2 — PUE Optimization
# ─────────────────────────────────────────────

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

    placement_rate = total_placed / total_arrived
    avg_pue = sum(pue_values) / max(1, len(pue_values))

    pue_score = max(0.01, 1.0 - (avg_pue - 1.2) / 0.8)
    safety_score = steps_safe / max(1, steps_total)

    raw_score = (0.4 * pue_score) + (0.4 * placement_rate) + (0.2 * safety_score)

    # Scale to (0.0001, 0.9999) — never touches 0 or 1
    score = clamp_score(raw_score * 0.9998 + 0.0001)

    return {
        "score": _round_score(score),
        "details": {
            "avg_pue": round(avg_pue, 3),
            "placement_rate": round(placement_rate, 4),
            "passed": score > 0.59,
        },
    }


# ─────────────────────────────────────────────
# TASK 3 — Cascade Recovery
# ─────────────────────────────────────────────

def grade_cascade_recovery(agent_fn, seed: int = 42) -> Dict[str, Any]:
    env = ThermalIntelligenceGrid(task="cascade_recovery", seed=seed)
    obs = env.reset()

    critical_breach = False
    failure_detected = False
    temps_after_failure = []

    pre_arrived = 0
    pre_placed = 0

    done = False

    while not done:
        action = agent_fn(obs)

        action = ThermalAction(
            workload_id=action.workload_id,
            target_rack=action.target_rack,
            fan_speed=max(0.1, min(0.99, action.fan_speed)),
        )

        obs, reward, done, info = env.step(action)
        state = env.state()

        if obs.cooling_failed and not failure_detected:
            failure_detected = True

        if failure_detected:
            temps_after_failure.append(info["max_temp"])
            if info["max_temp"] >= CRITICAL_TEMP:
                critical_breach = True
        else:
            pre_arrived = state["total_workloads_arrived"]
            pre_placed = state["total_workloads_placed"]

    total_arrived = state["total_workloads_arrived"]
    total_placed = state["total_workloads_placed"]

    post_arrived = total_arrived - pre_arrived
    post_placed = total_placed - pre_placed

    placement_rate = post_placed / max(1, post_arrived)

    # Use soft values instead of hard 0.01/0.99 to avoid edge-case rounding to 0 or 1
    survival_score = 0.05 if critical_breach else 0.95

    if temps_after_failure:
        safe_after = sum(1 for t in temps_after_failure if t < WARNING_TEMP)
        recovery_score = safe_after / len(temps_after_failure)
        # Clamp recovery_score away from exact 0 or 1
        recovery_score = clamp_score(recovery_score)
    else:
        recovery_score = 0.95

    raw_score = (
        0.4 * survival_score +
        0.4 * recovery_score +
        0.2 * placement_rate
    )

    # Scale to (0.0001, 0.9999) — never touches 0 or 1
    score = clamp_score(raw_score * 0.9998 + 0.0001)

    return {
        "score": _round_score(score),
        "details": {
            "critical_breach": critical_breach,
            "passed": score > 0.49,
        },
    }
