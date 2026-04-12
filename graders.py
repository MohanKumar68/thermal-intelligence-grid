"""
Task Graders for Thermal Intelligence Grid
Each grader runs a full episode and returns a score in [0.0, 1.0].
All graders are deterministic given the same seed.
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
# TASK 1 — Hotspot Prevention (Easy)
# Objective: Keep ALL racks below WARNING_TEMP (75°C) for the
#            entire 100-step episode.
# Score:     Fraction of steps where max rack temp < WARNING_TEMP.
#            Full 1.0 if never exceeded; 0.0 if exceeded every step.
# ─────────────────────────────────────────────────────────────

def grade_hotspot_prevention(agent_fn, seed: int = 42) -> Dict[str, Any]:
    """
    agent_fn: callable(obs: ThermalObservation) -> ThermalAction
    Returns: {"score": float, "details": dict}
    """
    env = ThermalIntelligenceGrid(task="hotspot_prevention", seed=seed)
    obs = env.reset()

    steps_safe = 0
    steps_total = 0
    max_temp_seen = 0.0
    done = False

    while not done:
        action = agent_fn(obs)
        # Clamp fan_speed to valid range defensively
        action = ThermalAction(
            workload_id=action.workload_id,
            target_rack=action.target_rack,
            fan_speed=max(0.1, min(1.0, action.fan_speed)),
        )
        obs, reward, done, info = env.step(action)
        steps_total += 1
        max_temp_seen = max(max_temp_seen, info["max_temp"])
        if info["max_temp"] < WARNING_TEMP:
            steps_safe += 1

    score = steps_safe / max(1, steps_total)

    return {
        "score": round(score, 4),
        "details": {
            "steps_safe": steps_safe,
            "steps_total": steps_total,
            "max_temp_seen": round(max_temp_seen, 2),
            "warning_threshold": WARNING_TEMP,
            "passed": score >= 0.9,  # pass if safe 90%+ of steps
        },
    }


# ─────────────────────────────────────────────────────────────
# TASK 2 — PUE Optimization (Medium)
# Objective: Achieve average PUE ≤ 1.4 while keeping all racks
#            below WARNING_TEMP AND placing ≥ 70% of workloads.
# Score:     Weighted combination:
#              40% PUE score (how close to 1.2 target)
#              40% Placement rate (workloads placed / arrived)
#              20% Safety (fraction of steps below WARNING_TEMP)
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
            fan_speed=max(0.1, min(1.0, action.fan_speed)),
        )
        obs, reward, done, info = env.step(action)
        steps_total += 1

        # Recompute PUE from state for grading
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

    # PUE score: 1.0 at PUE=1.2, 0.0 at PUE=2.0
    pue_score = max(0.0, 1.0 - (avg_pue - 1.2) / 0.8)

    safety_score = steps_safe / max(1, steps_total)

    score = 0.4 * pue_score + 0.4 * placement_rate + 0.2 * safety_score

    return {
        "score": round(score, 4),
        "details": {
            "avg_pue": round(avg_pue, 3),
            "pue_score": round(pue_score, 4),
            "placement_rate": round(placement_rate, 4),
            "safety_score": round(safety_score, 4),
            "total_placed": total_placed,
            "total_arrived": total_arrived,
            "passed": score >= 0.6,
        },
    }


# ─────────────────────────────────────────────────────────────
# TASK 3 — Cascade Recovery (Hard)
# Objective: When cooling fails mid-episode (step 20–40), the
#            agent must recover without any rack hitting CRITICAL_TEMP
#            (85°C), AND must continue placing workloads.
# Score:     40% Survival (no critical breach)
#            40% Recovery speed (how fast max temp drops after failure)
#            20% Throughput (placement rate after failure)
# ─────────────────────────────────────────────────────────────

def grade_cascade_recovery(agent_fn, seed: int = 42) -> Dict[str, Any]:
    env = ThermalIntelligenceGrid(task="cascade_recovery", seed=seed)
    obs = env.reset()

    critical_breach = False
    failure_detected_step = None
    temps_after_failure = []
    placements_after_failure = 0
    arrivals_after_failure = 0
    pre_failure_arrivals = 0
    pre_failure_placed = 0
    steps_total = 0
    done = False

    while not done:
        action = agent_fn(obs)
        action = ThermalAction(
            workload_id=action.workload_id,
            target_rack=action.target_rack,
            fan_speed=max(0.1, min(1.0, action.fan_speed)),
        )
        obs, reward, done, info = env.step(action)
        steps_total += 1
        state = env.state()

        # Detect failure event
        if obs.cooling_failed and failure_detected_step is None:
            failure_detected_step = steps_total

        # Track metrics relative to failure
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
    post_placement_rate = placements_after_failure / max(1, arrivals_after_failure)

    # Survival score: 1.0 if no critical breach, 0.0 if breached
    survival_score = 0.0 if critical_breach else 1.0

    # Recovery score: how quickly max temp falls back below WARNING_TEMP after failure
    # Measure fraction of post-failure steps where temp is under WARNING_TEMP
    if temps_after_failure:
        safe_after = sum(1 for t in temps_after_failure if t < WARNING_TEMP)
        recovery_score = safe_after / len(temps_after_failure)
    else:
        recovery_score = 1.0  # failure never happened (edge case)

    score = 0.4 * survival_score + 0.4 * recovery_score + 0.2 * post_placement_rate

    return {
        "score": round(score, 4),
        "details": {
            "critical_breach": critical_breach,
            "survival_score": survival_score,
            "recovery_score": round(recovery_score, 4),
            "post_placement_rate": round(post_placement_rate, 4),
            "failure_at_step": failure_detected_step,
            "steps_after_failure": len(temps_after_failure),
            "passed": score >= 0.5,
        },
    }
