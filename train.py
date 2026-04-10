from env.thermal_env import ThermalIntelligenceGrid, ThermalAction
from agent.ppo_agent import PPOAgent
from agent.memory import Memory
from utils.helper import flatten_state
from utils.logger import Logger

import numpy as np
import os
import matplotlib.pyplot as plt
import matplotlib

# 🔥 IMPORTANT: use non-GUI backend (for Docker/HF)
matplotlib.use('Agg')

# ── INIT ─────────────────────────────────────────────
env = ThermalIntelligenceGrid()
memory = Memory()
logger = Logger()

obs = env.reset()
state = flatten_state(obs.model_dump())

state_dim = len(state)
action_dim = 50

agent = PPOAgent(state_dim, action_dim)

max_episodes = 500
max_timesteps = 200


# ── ACTION MAPPER ────────────────────────────────────
def map_action(action, obs):
    pending = obs.pending_workloads

    rack = action % 10
    fan_level = action // 10
    fan_speed = max(0.1, min(1.0, fan_level / 5))

    if len(pending) == 0:
        return ThermalAction(
            workload_id=None,
            target_rack=None,
            fan_speed=fan_speed
        )

    wl = max(pending, key=lambda x: x["power"])

    return ThermalAction(
        workload_id=wl["id"],
        target_rack=int(rack),
        fan_speed=float(fan_speed)
    )


# ── TRAIN FUNCTION (IMPORTANT) ───────────────────────
def train_model(episodes=max_episodes, timesteps=max_timesteps):
    all_rewards = []

    for episode in range(episodes):

        obs = env.reset()
        state = flatten_state(obs.model_dump())

        total_reward = 0

        for t in range(timesteps):

            action = agent.select_action(state, memory)

            # small exploration
            if np.random.rand() < 0.01:
                action = np.random.randint(0, action_dim)

            action_obj = map_action(action, obs)

            next_obs, reward_obj, done, _ = env.step(action_obj)

            next_state = flatten_state(next_obs.model_dump())

            # ✅ reward already in 0–1
            reward = reward_obj.total

            memory.rewards.append(reward)
            memory.dones.append(done)

            state = next_state
            obs = next_obs
            total_reward += reward

            if done:
                break

        # 🔥 PPO normalization (training only)
        rewards = np.array(memory.rewards)
        if len(rewards) > 1:
            rewards = (rewards - rewards.mean()) / (rewards.std() + 1e-7)
            memory.rewards = rewards.tolist()

        agent.update(memory)
        memory.clear()

        all_rewards.append(total_reward)
        logger.log(episode, total_reward)

        print(f"Episode {episode} | Reward: {round(total_reward, 4)}")

    return all_rewards


# ── PLOTTING FUNCTION ────────────────────────────────
def plot_rewards(all_rewards):
    os.makedirs("plots", exist_ok=True)

    window = 20
    if len(all_rewards) >= window:
        smoothed = np.convolve(all_rewards, np.ones(window)/window, mode='valid')
    else:
        smoothed = all_rewards

    plt.figure(figsize=(10, 5))

    plt.plot(all_rewards, alpha=0.3, label="Raw Reward")

    if len(all_rewards) >= window:
        plt.plot(range(window-1, len(all_rewards)), smoothed,
                 linewidth=2, label="Smoothed Reward")

    plt.xlabel("Episodes")
    plt.ylabel("Total Reward")
    plt.title("Training Reward (Normalized PPO)")
    plt.legend()
    plt.grid(True)

    file_path = "plots/reward_plot.png"
    plt.savefig(file_path)

    print(f"✅ Plot saved at: {file_path}")


# ── MAIN (SAFE ENTRY POINT) ──────────────────────────
if __name__ == "__main__":
    rewards = train_model()
    plot_rewards(rewards)