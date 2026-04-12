import os
from openai import OpenAI

from thermal_env import ThermalAction
from graders import (
    grade_hotspot_prevention,
    grade_pue_optimization,
    grade_cascade_recovery,
)

# ✅ USE PROVIDED ENV VARIABLES (VERY IMPORTANT)
client = OpenAI(
    base_url=os.environ["API_BASE_URL"],
    api_key=os.environ["API_KEY"],
)


# ✅ LLM-BASED AGENT
def agent_fn(obs):
    try:
        prompt = f"""
You are controlling a thermal data center.

Rack temperatures: {obs.rack_temps}

Choose:
- target_rack (0-9)
- fan_speed (0 to 1)

Respond in JSON:
{{"target_rack": int, "fan_speed": float}}
"""

        response = client.chat.completions.create(
            model="gpt-4o-mini",
            messages=[{"role": "user", "content": prompt}],
            temperature=0.2,
        )

        text = response.choices[0].message.content

        import json
        data = json.loads(text)

        return ThermalAction(
            workload_id=None,
            target_rack=data.get("target_rack", 0),
            fan_speed=data.get("fan_speed", 0.5),
        )

    except Exception as e:
        # ✅ FALLBACK (VERY IMPORTANT)
        return ThermalAction(
            workload_id=None,
            target_rack=obs.rack_temps.index(min(obs.rack_temps)),
            fan_speed=0.5,
        )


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
        return 0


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
