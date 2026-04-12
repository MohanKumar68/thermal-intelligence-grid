import numpy as np
from openenv.core.env_server.interfaces import Environment
from openenv.core.env_server.types import State

try:
    from ..models import ThermalIntelligenceGridAction, ThermalIntelligenceGridObservation
except ImportError:
    from models import ThermalIntelligenceGridAction, ThermalIntelligenceGridObservation


class ThermalIntelligenceGridEnvironment(Environment):

    SUPPORTS_CONCURRENT_SESSIONS: bool = True

    def __init__(self):
        self.num_racks = 10
        self.step_count = 0
        self.episode_id = None
        self.reset()

    # ✅ RESET (must return ONLY Observation model)
    def reset(self):
        self.step_count = 0
        self.episode_id = "episode-" + str(np.random.randint(1000))

        # Initialize temperatures and power
        self.rack_temps = np.random.uniform(65, 80, self.num_racks).tolist()
        self.rack_power = np.random.uniform(200, 400, self.num_racks).tolist()

        return ThermalIntelligenceGridObservation(
            rack_temps=self.rack_temps,
            rack_power=self.rack_power
        )

    def step(self, action: ThermalIntelligenceGridAction):
        self.step_count += 1

        # ✅ SAFE handling
        fan_speed = action.fan_speed

        if not fan_speed or len(fan_speed) != self.num_racks:
            fan_speed = [50] * self.num_racks  # fallback

        # Clamp values (important)
        fan_speed = [max(0, min(100, f)) for f in fan_speed]

        # Apply cooling
        for i in range(self.num_racks):
            cooling_effect = fan_speed[i] * 0.12
            heat_noise = np.random.uniform(-0.5, 1.5)

            self.rack_temps[i] = self.rack_temps[i] - cooling_effect + heat_noise
            self.rack_temps[i] = max(20, min(100, self.rack_temps[i]))

        # Reward
        reward = 0
        for temp in self.rack_temps:
            if temp > 85:
                reward -= 10
            elif temp > 75:
                reward -= 5
            elif temp < 60:
                reward -= 1
            else:
                reward += 2

        reward -= sum(fan_speed) * 0.01

        done = self.step_count >= 100

        return {
            "observation": ThermalIntelligenceGridObservation
            (
            rack_temps=self.rack_temps,
            rack_power=self.rack_power
            ),
    "reward": reward,
    "done": done
}

    # ✅ STATE (required for OpenEnv)
    @property
    def state(self) -> State:
        return State(
            episode_id=self.episode_id,
            step_count=self.step_count
        )