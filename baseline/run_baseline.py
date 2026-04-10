"""
Baseline Inference Script — Thermal Intelligence Grid
Runs agents against all 3 tasks and reports reproducible scores.

Usage:
    # No API key needed — runs random + greedy agents
    python baseline/run_baseline.py

    # With API key — also runs LLM agent
    set OPENAI_API_KEY=sk-...        (Windows)
    export OPENAI_API_KEY=sk-...     (Mac/Linux)
    python baseline/run_baseline.py
"""

import os
import sys
import json
import time
import random as _random

# Add project root to path so imports work from anywhere
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from env.thermal_env import ThermalObservation, ThermalAction, NUM_RACKS
from tasks.graders import (
    grade_hotspot_prevention,
    grade_pue_optimization,
    grade_cascade_recovery,
)

# ── Config ────────────────────────────────────────────────────
OPENAI_API_KEY = os.environ.get("OPENAI_API_KEY", "")
OPENAI_MODEL   = os.environ.get("OPENAI_MODEL", "gpt-4o-mini")
SEED           = 42


# ── Random Agent ──────────────────────────────────────────────

def random_agent(obs: ThermalObservation) -> ThermalAction:
    """Dumb random agent — lower bound baseline."""
    wl_id = None
    rack  = None
    if obs.pending_workloads:
        wl_id = _random.choice(obs.pending_workloads)["id"]
        rack  = _random.randint(0, NUM_RACKS - 1)
    return ThermalAction(
        workload_id=wl_id,
        target_rack=rack,
        fan_speed=round(_random.uniform(0.2, 1.0), 2),
    )


# ── Greedy Heuristic Agent ────────────────────────────────────

def greedy_agent(obs: ThermalObservation) -> ThermalAction:
    """
    Rule-based greedy agent — strong non-ML baseline.
    Places workloads on the coolest rack.
    Scales fan speed based on hottest rack temperature.
    """
    max_temp = max(obs.rack_temps)

    if max_temp < 50:
        fan = 0.3
    elif max_temp < 65:
        fan = 0.5
    elif max_temp < 75:
        fan = 0.7
    else:
        fan = 1.0

    # Cooling failure: fan is hardware-capped at 0.3
    if obs.cooling_failed:
        fan = 0.3

    wl_id       = None
    target_rack = None
    if obs.pending_workloads:
        # Pick highest priority or longest-waiting workload
        wl = max(
            obs.pending_workloads,
            key=lambda w: (w["priority"] == "high", w["age"])
        )
        wl_id       = wl["id"]
        target_rack = min(range(NUM_RACKS), key=lambda i: obs.rack_temps[i])

    return ThermalAction(workload_id=wl_id, target_rack=target_rack, fan_speed=fan)


# ── LLM Agent ─────────────────────────────────────────────────

SYSTEM_PROMPT = """You are an AI agent managing a 10-rack data center.
Your goal: place workloads efficiently while keeping rack temperatures safe.

Each step you receive the current environment state as JSON.
You must respond with ONLY a valid JSON object — no extra text — with these fields:
{
  "workload_id": "<id of workload to place, or null>",
  "target_rack":  <integer 0-9, or null>,
  "fan_speed":    <float between 0.1 and 1.0>
}

Guidelines:
- Place workloads on the coolest rack available.
- Increase fan_speed if any rack temp exceeds 70C.
- During cooling failure (cooling_failed=true), set fan_speed=0.3.
- Never leave high-priority workloads waiting more than 5 steps.
- Aim for fan_speed around 0.5-0.6 normally for energy efficiency.
"""

def obs_to_prompt(obs: ThermalObservation) -> str:
    return json.dumps({
        "rack_temps":        [round(t, 1) for t in obs.rack_temps],
        "rack_power":        [round(p, 2) for p in obs.rack_power],
        "fan_speed":         round(obs.fan_speed, 2),
        "cooling_failed":    obs.cooling_failed,
        "step":              obs.step_count,
        "pending_workloads": [
            {
                "id":       w["id"],
                "type":     w["type"],
                "power":    round(w["power"], 2),
                "priority": w["priority"],
                "age":      w["age"],
            }
            for w in obs.pending_workloads[:5]
        ],
    })

def llm_agent(obs: ThermalObservation) -> ThermalAction:
    """
    LLM agent using OpenAI API.
    Falls back to greedy_agent if API key is missing or call fails.
    """
    if not OPENAI_API_KEY:
        # No key available — silently fall back to greedy
        return greedy_agent(obs)

    try:
        from openai import OpenAI
        client = OpenAI(api_key=OPENAI_API_KEY)
        response = client.chat.completions.create(
            model=OPENAI_MODEL,
            messages=[
                {"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user",   "content": obs_to_prompt(obs)},
            ],
            temperature=0.0,
            max_tokens=120,
        )
        raw = response.choices[0].message.content.strip()
        if raw.startswith("```"):
            raw = raw.split("```")[1]
            if raw.startswith("json"):
                raw = raw[4:]
        data = json.loads(raw)
        return ThermalAction(
            workload_id=data.get("workload_id"),
            target_rack=data.get("target_rack"),
            fan_speed=float(data.get("fan_speed", 0.5)),
        )
    except Exception as e:
        print(f"  [LLM fallback at step {obs.step_count}: {e}]")
        return ThermalAction(workload_id=None, target_rack=None, fan_speed=0.8)


# ── Run all 3 tasks for one agent ─────────────────────────────

def run_all(agent_fn, agent_name: str, seed: int = SEED):
    print(f"\n{'='*55}")
    print(f"  Agent : {agent_name}")
    print(f"  Seed  : {seed}")
    print(f"{'='*55}")

    results = {}
    tasks = [
        ("hotspot_prevention", "Task 1 — Hotspot Prevention (Easy)",  grade_hotspot_prevention),
        ("pue_optimization",   "Task 2 — PUE Optimization (Medium)",  grade_pue_optimization),
        ("cascade_recovery",   "Task 3 — Cascade Recovery (Hard)",    grade_cascade_recovery),
    ]

    for task_id, task_label, grader_fn in tasks:
        print(f"\n  {task_label}")
        print(f"  {'─'*48}")
        t0     = time.time()
        result = grader_fn(agent_fn, seed=seed)
        elapsed = time.time() - t0

        score  = result["score"]
        passed = result["details"].get("passed", False)
        status = "PASS" if passed else "FAIL"

        print(f"  Score : {score:.4f}  [{status}]  ({elapsed:.1f}s)")
        for k, v in result["details"].items():
            if k != "passed":
                print(f"    {k}: {v}")

        results[task_id] = result

    avg = sum(r["score"] for r in results.values()) / 3
    print(f"\n  {'─'*48}")
    print(f"  Average : {avg:.4f}")
    print(f"{'='*55}\n")
    return results, avg


# ── Entry point ───────────────────────────────────────────────

if __name__ == "__main__":
    print("\n╔══════════════════════════════════════════════════════╗")
    print("║   Thermal Intelligence Grid — Baseline Evaluation    ║")
    print("╚══════════════════════════════════════════════════════╝")

    has_key = bool(OPENAI_API_KEY)
    if not has_key:
        print("\n  NOTE: OPENAI_API_KEY not set.")
        print("  Running Random + Greedy agents only.")
        print("  Set the key to also run the LLM agent.\n")

    all_results = {}

    # 1. Random agent
    _random.seed(SEED)
    r_res, r_avg = run_all(random_agent, "Random Agent", seed=SEED)
    all_results["random"] = {"avg": r_avg, "tasks": r_res}

    # 2. Greedy agent
    g_res, g_avg = run_all(greedy_agent, "Greedy Heuristic", seed=SEED)
    all_results["greedy"] = {"avg": g_avg, "tasks": g_res}

    # 3. LLM agent (only if API key is set)
    l_avg = None
    if has_key:
        l_res, l_avg = run_all(llm_agent, f"LLM Agent ({OPENAI_MODEL})", seed=SEED)
        all_results["llm"] = {"avg": l_avg, "tasks": l_res}

    # Summary table
    print("\n╔══════════════════════════════════════════════════════╗")
    print("║                  SUMMARY TABLE                      ║")
    print("╠══════════════════════════════════════╦══════════════╣")
    print("║ Agent                                ║  Avg Score   ║")
    print("╠══════════════════════════════════════╬══════════════╣")
    print(f"║ Random Agent                         ║    {r_avg:.4f}      ║")
    print(f"║ Greedy Heuristic                     ║    {g_avg:.4f}      ║")
    if l_avg is not None:
        print(f"║ LLM Agent ({OPENAI_MODEL:<14})       ║    {l_avg:.4f}      ║")
    else:
        print( "║ LLM Agent                            ║  (no API key) ║")
    print("╚══════════════════════════════════════╩══════════════╝\n")

    # Save to JSON
    with open("baseline_results.json", "w") as f:
        json.dump({"seed": SEED, "model": OPENAI_MODEL, "results": all_results}, f, indent=2)
    print("Results saved to baseline_results.json")