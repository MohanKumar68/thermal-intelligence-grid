import os
from typing import List, Optional
from openai import OpenAI

from env.thermal_env import ThermalAction
from tasks.graders import (
    grade_hotspot_prevention,
    grade_pue_optimization,
    grade_cascade_recovery,
)

# ✅ EXACTLY as hackathon requires
API_KEY = os.getenv("HF_TOKEN") or os.getenv("API_KEY")
API_BASE_URL = os.getenv("API_BASE_URL") or "https://router.huggingface.co/v1"
MODEL_NAME = os.getenv("MODEL_NAME") or "Qwen/Qwen2.5-72B-Instruct"

client = OpenAI(base_url=API_BASE_URL, api_key=API_KEY)

BENCHMARK = "thermal_intelligence_grid"


# ✅ EXACT LOG FORMAT REQUIRED
def log_start(task: str, env: str, model: str) -> None:
    print(f"[START] task={task} env={env} model={model}", flush=True)


def log_step(step: int, action: str, reward: float, done: bool, error: Optional[str]) -> None:
    error_val = error if error else "null"
    done_val = str(done).lower()
    print(
        f"[STEP] step={step} action={action} reward={reward:.2f} done={done_val} error={error_val}",
        flush=True,
    )


def log_end(success: bool, steps: int, score: float, rewards: List[float]) -> None:
    rewards_str = ",".join(f"{r:.2f}" for r in rewards)
    print(
        f"[END] success={str(success).lower()} steps={steps} score={score:.3f} rewards={rewards_str}",
        flush=True,
    )


def _safe_score(score: float) -> float:
    """Strictly enforce score is in open interval (0, 1)."""
    return max(0.0001, min(0.9999, float(score)))


def _llm_decide_fan_speed(obs) -> float:
    """Call LLM through hackathon proxy to decide fan speed."""
    try:
        max_temp = max(obs.rack_temps)
        avg_temp = sum(obs.rack_temps) / len(obs.rack_temps)
        response = client.chat.completions.create(
            model=MODEL_NAME,
            messages=[
                {
                    "role": "system",
                    "content": (
                        "You are a data center thermal controller. "
                        "Given rack temperatures, respond with ONLY a single float "
                        "between 0.1 and 0.9 representing required fan speed. "
                        "Higher temperature requires higher fan speed. No explanation."
                    ),
                },
                {
                    "role": "user",
                    "content": (
                        f"Max rack temp: {max_temp:.1f}C, "
                        f"Avg rack temp: {avg_temp:.1f}C, "
                        f"Warning threshold: 75C, Critical: 85C. "
                        f"What fan speed (0.1-0.9)?"
                    ),
                },
            ],
            max_tokens=10,
            temperature=0.1,
        )
        text = response.choices[0].message.content.strip()
        fan_speed = float(text)
        return max(0.1, min(0.9, fan_speed))
    except Exception as e:
        # Fallback: rule-based
        max_temp = max(obs.rack_temps)
        return min(0.9, max(0.1, (max_temp - 30) / 60))


def run_task(task_name: str, grader) -> float:
    rewards: List[float] = []
    steps_taken = 0
    score = 0.0
    success = False

    log_start(task=task_name, env=BENCHMARK, model=MODEL_NAME)

    try:
        # We need step-level logging so wrap agent_fn to capture steps
        step_counter = [0]

        def agent_fn(obs):
            step_counter[0] += 1
            step = step_counter[0]

            fan_speed = _llm_decide_fan_speed(obs)

            if obs.pending_workloads:
                wl = obs.pending_workloads[0]
                action = ThermalAction(
                    workload_id=wl["id"],
                    target_rack=obs.rack_temps.index(min(obs.rack_temps)),
                    fan_speed=fan_speed,
                )
            else:
                action = ThermalAction(
                    workload_id=None,
                    target_rack=None,
                    fan_speed=fan_speed,
                )

            # Log each step — done=false during episode, grader controls termination
            log_step(
                step=step,
                action=f"fan_speed={fan_speed:.2f}",
                reward=0.00,
                done=False,
                error=None,
            )
            rewards.append(0.00)
            return action

        result = grader(agent_fn, seed=42)
        steps_taken = step_counter[0]
        score = _safe_score(result["score"])
        success = score > 0.5

    except Exception as e:
        print(f"[DEBUG] Task {task_name} failed: {e}", flush=True)
        score = 0.0001
        success = False

    finally:
        log_end(
            success=success,
            steps=steps_taken,
            score=score,
            rewards=rewards,
        )

    return score


def main():
    all_scores = []

    all_scores.append(run_task("hotspot_prevention", grade_hotspot_prevention))
    all_scores.append(run_task("pue_optimization", grade_pue_optimization))
    all_scores.append(run_task("cascade_recovery", grade_cascade_recovery))

    final = _safe_score(sum(all_scores) / len(all_scores))

    print("========== FINAL SCORE ==========", flush=True)
    print(final, flush=True)


if __name__ == "__main__":
    main()
