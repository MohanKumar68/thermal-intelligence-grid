from env.thermal_env import ThermalIntelligenceGrid, ThermalAction
from utils.helper import flatten_state

import numpy as np
import random

# ⚙️ CONFIG
action_dim = 50


# 🔹 SIMPLE AI AGENT (No Torch)
class SimpleAgent:
    def __init__(self, state_dim, action_dim):
        self.state_dim = state_dim
        self.action_dim = action_dim

        # Random weights (simulate trained model)
        self.weights = np.random.rand(state_dim, action_dim)

    def act(self, state):
        # Linear policy (state → action scores)
        scores = np.dot(state, self.weights)

        # Pick best action
        return int(np.argmax(scores))


# 🔹 BASELINE SYSTEM (simple heuristic)
def run_baseline(env, steps=100):
    obs = env.reset()

    temps = []
    rewards = []

    for _ in range(steps):

        pending = obs.pending_workloads

        if len(pending) > 0:
            wl = pending[0]
            action = ThermalAction(
                workload_id=wl["id"],
                target_rack=random.randint(0, 9),
                fan_speed=0.5
            )
        else:
            action = ThermalAction(
                workload_id=None,
                target_rack=None,
                fan_speed=0.5
            )

        obs, reward_obj, done, _ = env.step(action)

        temps.append(max(obs.rack_temps))
        rewards.append(reward_obj.total)

        if done:
            break

    return np.mean(temps), np.mean(rewards)


# 🔹 AI SYSTEM (NO TORCH)
def run_ai(env, agent, steps=100):
    obs = env.reset()
    state = flatten_state(obs.model_dump())

    temps = []
    rewards = []

    for _ in range(steps):

        # ✅ Pure NumPy inference
        action_idx = agent.act(state)

        # decode action
        rack = action_idx % 10
        fan_level = action_idx // 10
        fan_speed = max(0.1, min(1.0, fan_level / 5))

        pending = obs.pending_workloads

        if len(pending) > 0:
            wl = pending[0]
            action = ThermalAction(
                workload_id=wl["id"],
                target_rack=rack,
                fan_speed=fan_speed
            )
        else:
            action = ThermalAction(
                workload_id=None,
                target_rack=None,
                fan_speed=fan_speed
            )

        obs, reward_obj, done, _ = env.step(action)

        state = flatten_state(obs.model_dump())

        temps.append(max(obs.rack_temps))
        rewards.append(reward_obj.total)

        if done:
            break

    return np.mean(temps), np.mean(rewards)


# 🔥 MAIN COMPARISON
def main():
    dummy_env = ThermalIntelligenceGrid()
    state = flatten_state(dummy_env.reset().model_dump())
    state_dim = len(state)

    agent = SimpleAgent(state_dim, action_dim)

    baseline_temps = []
    ai_temps = []
    baseline_rewards = []
    ai_rewards = []

    for _ in range(10):
        env1 = ThermalIntelligenceGrid()
        env2 = ThermalIntelligenceGrid()

        bt, br = run_baseline(env1)
        at, ar = run_ai(env2, agent)

        baseline_temps.append(bt)
        ai_temps.append(at)
        baseline_rewards.append(br)
        ai_rewards.append(ar)

    print("\n===== FINAL RESULTS (NO TORCH AI) =====")

    print(f"Baseline Temp: {np.mean(baseline_temps):.2f}")
    print(f"AI Temp:       {np.mean(ai_temps):.2f}")

    print(f"\nBaseline Reward: {np.mean(baseline_rewards):.2f}")
    print(f"AI Reward:       {np.mean(ai_rewards):.2f}")

    print("\nImprovement:")
    print(f"Temp Change: {np.mean(baseline_temps) - np.mean(ai_temps):.2f}")
    print(f"Reward Change: {np.mean(ai_rewards) - np.mean(baseline_rewards):.2f}")


if __name__ == "__main__":
    main()