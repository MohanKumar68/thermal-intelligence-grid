import os
from openai import OpenAI

from env.thermal_env import ThermalAction
from tasks.graders import (
    grade_hotspot_prevention,
    grade_pue_optimization,
    grade_cascade_recovery,
)

# ENV VARS
API_BASE_URL = os.getenv("API_BASE_URL", "https://api.openai.com/v1")
MODEL_NAME = os.getenv("MODEL_NAME", "gpt-4o-mini")

client = OpenAI(
    base_url=API_BASE_URL,
    api_key=os.getenv("OPENAI_API_KEY")
)


# ✅ FIXED AGENT (returns ThermalAction)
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


def run_task(name, grader):
    print("[START]")
    print(f"task: {name}\n")

    print("[STEP]")
    print("action: rule-based policy")
    print("reward: computed internally\n")

    result = grader(agent_fn, seed=42)

    print("[END]")
    print(f"score: {result['score']}\n")

    return result["score"]


def main():
    scores = []

    scores.append(run_task("hotspot_prevention", grade_hotspot_prevention))
    scores.append(run_task("pue_optimization", grade_pue_optimization))
    scores.append(run_task("cascade_recovery", grade_cascade_recovery))

    final = sum(scores) / len(scores)

    print("========== FINAL SCORE ==========")
    print(round(final, 3))


if __name__ == "__main__":
    main()