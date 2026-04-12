import os
from openai import OpenAI

# 1. Grab the environment variables injected by the validator
# Do NOT hardcode your own key or URL here!
api_base_url = os.environ.get("API_BASE_URL")
api_key = os.environ.get("API_KEY")

# 2. Initialize the client using these specific variables
client = OpenAI(
    base_url=api_base_url, 
    api_key=api_key
)

# 3. When you make a call, use the MODEL_NAME from the environment too
model_to_use = os.environ.get("MODEL_NAME", "gpt-4o") # Default to a standard name if empty

def get_llm_response(prompt):
    response = client.chat.completions.create(
        model=model_to_use,
        messages=[{"role": "user", "content": prompt}]
    )
    return response.choices[0].message.content
from thermal_env import ThermalAction
from graders import (
    grade_hotspot_prevention,
    grade_pue_optimization,
    grade_cascade_recovery,
)


# ✅ SIMPLE RULE-BASED AGENT
def agent_fn(obs):
    # If workloads exist → assign to coolest rack
    if hasattr(obs, "pending_workloads") and obs.pending_workloads:
        wl = obs.pending_workloads[0]

        return ThermalAction(
            workload_id=wl["id"],
            target_rack=obs.rack_temps.index(min(obs.rack_temps)),
            fan_speed=0.6,
        )

    # Default fallback
    return ThermalAction(
        workload_id=None,
        target_rack=None,
        fan_speed=0.5,
    )


# ✅ RUN TASK
def run_task(name, grader):
    print("[START]")
    print(f"task: {name}\n")

    try:
        result = grader(agent_fn, seed=42)

        print("[END]")
        print(f"score: {result['score']}\n")

        return result["score"]

    except Exception as e:
        print(f"[ERROR] {name} failed:", str(e))
        return 0  # prevent crash


# ✅ MAIN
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
