from fastapi import FastAPI
from server.thermal_intelligence_grid_environment import ThermalIntelligenceGridEnvironment
from models import ThermalIntelligenceGridAction

app = FastAPI()

env = ThermalIntelligenceGridEnvironment()


@app.post("/reset")
def reset():
    obs = env.reset()
    return {
        "rack_temps": obs.rack_temps,
        "rack_power": obs.rack_power
    }


@app.post("/step")
def step(action: dict):
    act = ThermalIntelligenceGridAction(**action["action"])
    result = env.step(act)
    return result


@app.get("/state")
def state():
    return {
        "episode_id": env.state.episode_id,
        "step_count": env.state.step_count
    }