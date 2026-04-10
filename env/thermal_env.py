from pydantic import BaseModel
from typing import List, Optional, Dict
import numpy as np
import random

# ✅ REQUIRED CONSTANTS (FOR GRADERS)
CRITICAL_TEMP = 85
WARNING_TEMP = 75
NUM_RACKS = 10
MAX_STEPS = 100


# ── MODELS ───────────────────────────────────────────
class ThermalObservation(BaseModel):
    rack_temps: List[float]
    rack_power: List[float]
    fan_speed: float
    pending_workloads: List[Dict]
    step_count: int
    cooling_failed: bool


class ThermalAction(BaseModel):
    workload_id: Optional[str]
    target_rack: Optional[int]
    fan_speed: float


class ThermalReward(BaseModel):
    total: float


# ── ENV ──────────────────────────────────────────────
class ThermalIntelligenceGrid:

    def __init__(self, task="hotspot_prevention", seed=42):
        self.task = task
        random.seed(seed)
        np.random.seed(seed)
        self.reset()

    def reset(self):
        self.step_count = 0
        self.cooling_failed = False

        self.rack_temps = np.random.uniform(30, 40, size=NUM_RACKS).tolist()
        self.rack_power = np.zeros(NUM_RACKS).tolist()
        self.fan_speed = 0.5

        self.pending_workloads = self._generate_workloads()

        # ✅ REQUIRED FOR GRADERS
        self.total_workloads_arrived = len(self.pending_workloads)
        self.total_workloads_placed = 0

        return self._get_obs()

    def _generate_workloads(self):
        return [
            {
                "id": f"w{i}",
                "power": random.uniform(0.2, 0.8),
                "priority": random.choice(["low", "medium", "high"])
            }
            for i in range(5)
        ]

    def step(self, action: ThermalAction):
        self.step_count += 1

        # Cooling failure (task 3)
        if self.task == "cascade_recovery" and 20 < self.step_count < 40:
            self.cooling_failed = True

        self.fan_speed = max(0.1, min(1.0, action.fan_speed))

        if self.cooling_failed:
            self.fan_speed = min(self.fan_speed, 0.3)

        # Workload placement
        if action.workload_id and action.target_rack is not None:
            for w in self.pending_workloads:
                if w["id"] == action.workload_id:
                    self.rack_power[action.target_rack] += w["power"]
                    self.pending_workloads.remove(w)
                    self.total_workloads_placed += 1
                    break

        # Temperature update
        for i in range(NUM_RACKS):
            heat = self.rack_power[i] * 5
            cooling = self.fan_speed * 4
            self.rack_temps[i] += heat - cooling + np.random.normal(0, 0.5)

        self.rack_temps = [max(25, min(100, t)) for t in self.rack_temps]

        reward = self._compute_reward()

        done = self.step_count >= MAX_STEPS

        # ✅ IMPORTANT: graders need this
        info = {
            "max_temp": max(self.rack_temps)
        }

        return self._get_obs(), ThermalReward(total=reward), done, info

    def state(self):
        return {
            "rack_temps": self.rack_temps,
            "rack_power": self.rack_power,
            "fan_speed": self.fan_speed,
            "step_count": self.step_count,
            "cooling_failed": self.cooling_failed,
            "total_workloads_arrived": self.total_workloads_arrived,
            "total_workloads_placed": self.total_workloads_placed,
        }

    def _get_obs(self):
        return ThermalObservation(
            rack_temps=self.rack_temps,
            rack_power=self.rack_power,
            fan_speed=self.fan_speed,
            pending_workloads=self.pending_workloads,
            step_count=self.step_count,
            cooling_failed=self.cooling_failed
        )

    def _compute_reward(self):
        max_temp = max(self.rack_temps)

        # Safety (0 → 1)
        safety = 1.0 if max_temp < WARNING_TEMP else max(0.0, 1 - (max_temp - WARNING_TEMP) / 25)

        # Energy (0 → 1)
        energy = 1.0 - self.fan_speed

    # Performance (0 → 1)
        perf = 1.0 - len(self.pending_workloads) / 5

    # Smoothness (normalized safely)
        std = np.std(self.rack_temps)
        smooth = max(0.0, 1.0 - std / 50.0)

    # Weighted sum
        reward = 0.4 * safety + 0.3 * energy + 0.2 * perf + 0.1 * smooth

    # ✅ FINAL GUARANTEE (STRICT NORMALIZATION)
        reward = max(0.0, min(1.0, reward))

        return float(reward)