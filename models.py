from openenv.core.env_server.types import Action, Observation
from pydantic import Field
from typing import List


class ThermalIntelligenceGridAction(Action):
    """Action: control fan speeds for each rack"""

    fan_speed: List[float] = Field(
        ..., description="Fan speed for each rack (0–100)"
    )


class ThermalIntelligenceGridObservation(Observation):
    """Observation: current thermal state"""

    rack_temps: List[float] = Field(
        ..., description="Temperature of each rack"
    )

    rack_power: List[float] = Field(
        ..., description="Power consumption of each rack"
    )