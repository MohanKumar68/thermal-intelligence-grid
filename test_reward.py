from env.thermal_env import ThermalIntelligenceGrid, ThermalAction
import numpy as np

# create environment
env = ThermalIntelligenceGrid()
obs = env.reset()

rewards = []

print("Testing reward normalization...\n")

for step in range(50):
    action = ThermalAction(
        workload_id=None,
        target_rack=None,
        fan_speed=np.random.uniform(0.1, 1.0)
    )

    obs, reward, done, info = env.step(action)

    rewards.append(reward.total)

    print(f"Step {step} → Reward: {reward.total}")

# final check
print("\n========== RESULT ==========")
print("Min Reward:", min(rewards))
print("Max Reward:", max(rewards))

# validation
if min(rewards) < 0 or max(rewards) > 1:
    print("❌ ERROR: Reward NOT normalized")
else:
    print("✅ SUCCESS: Reward properly normalized (0–1)")