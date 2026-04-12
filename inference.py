import os
from openai import OpenAI

from env.thermal_env import ThermalAction
from tasks.graders import (
    grade_hotspot_prevention,
    grade_pue_optimization,
    grade_cascade_recovery,
)

API_BASE_URL = os.getenv("API_BASE_URL", "https://api.openai.com/v1")
MODEL_NAME = os.getenv("MODEL_NAME", "gpt-4o-mini")

client = OpenAI(
    base_url=API_BASE_URL,
    api_key=os.getenv("OPENAI_API_KEY")
)


def agent_fn(obs):
    if obs.pending_workloads:
        wl = obs.pending_workloads[0]
        return ThermalAction(
            workload_id=wl["id"],
            target_rack=obs.rack_temps.index(min(obs.rack_temps)),
            fan_speed=0.6,
        )
    return ThermalAction(
        workload_id=None,
        target_rack=None,
        fan_speed=0.5,
    )


def _safe_final_score(score: float) -> float:
    """Ensure final score is strictly in (0, 1)."""
    return max(0.0001, min(0.9999, float(score)))


def run_task(name, grader):
    print("[START]")
    print(f"task: {name}\n")

    print("[STEP]")
    print("action: rule-based policy")
    print("reward: computed internally\n")

    result = grader(agent_fn, seed=42)

    # Ensure individual task score is safe before returning
    safe_score = _safe_final_score(result["score"])

    print("[END]")
    print(f"score: {safe_score}\n")

    return safe_score


def main():
    scores = []

    scores.append(run_task("hotspot_prevention", grade_hotspot_prevention))
    scores.append(run_task("pue_optimization", grade_pue_optimization))
    scores.append(run_task("cascade_recovery", grade_cascade_recovery))

    final = _safe_final_score(sum(scores) / len(scores))

    print("========== FINAL SCORE ==========")
    print(final)


if __name__ == "__main__":
    main()
