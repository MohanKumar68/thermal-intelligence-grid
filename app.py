from fastapi import FastAPI, Request
from fastapi.responses import FileResponse, Response, HTMLResponse

import sys
import os
import threading
import time
import io

# ── PATH SETUP ────────────────────────────────────────────────
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, BASE_DIR)

# ── IMPORTS ───────────────────────────────────────────────────
from env.thermal_env import ThermalIntelligenceGrid, ThermalAction
from utils.helper import flatten_state

# RL training imports
from train import env as train_env, agent as train_agent, map_action

# compare
from compare import main as compare_main

# ── FASTAPI INIT ──────────────────────────────────────────────
app = FastAPI(title="Thermal Intelligence Grid", version="3.0.0")

# ── GLOBAL STATE (for UI) ─────────────────────────────────────
training_data = {
    "episode": 0,
    "reward": 0,
    "running": False
}

# ── ENV INSTANCES ─────────────────────────────────────────────
envs = {
    "hotspot_prevention": ThermalIntelligenceGrid(task="hotspot_prevention", seed=42),
    "pue_optimization":   ThermalIntelligenceGrid(task="pue_optimization",   seed=42),
    "cascade_recovery":   ThermalIntelligenceGrid(task="cascade_recovery",   seed=42),
}

# ── FAVICON ───────────────────────────────────────────────────
@app.get("/favicon.ico")
def favicon():
    svg = """<svg xmlns='http://www.w3.org/2000/svg' viewBox='0 0 100 100'>
      <text y='.9em' font-size='90'>🌡</text>
    </svg>"""
    return Response(content=svg, media_type="image/svg+xml")

# ── DASHBOARD ─────────────────────────────────────────────────
@app.get("/")
def dashboard():
    html_path = os.path.join(BASE_DIR, "thermal-dashboard.html")

    if not os.path.exists(html_path):
        return HTMLResponse(
            content=f"<h3>Dashboard not found</h3><p>{html_path}</p>",
            status_code=404,
        )

    return FileResponse(html_path, media_type="text/html")

# ── OPENENV API ───────────────────────────────────────────────

# ✅ RESET (Validator-safe)
@app.get("/reset")
def reset(task: str = "hotspot_prevention"):
    if task not in envs:
        return {"error": f"Unknown task '{task}'"}

    obs = envs[task].reset()
    return {"state": obs.model_dump()}


# ✅ STEP (RL-integrated + robust parsing)
@app.post("/step")
async def step(request: Request, task: str = "hotspot_prevention"):
    if task not in envs:
        return {"error": f"Unknown task '{task}'"}

    env = envs[task]

    # Get current state
    current_obs = env.state()

    # Flatten for RL agent
    state_vec = flatten_state(current_obs)

    # ✅ RL agent selects action
    rl_action = train_agent.select_action(state_vec, None)

    # Convert RL action → environment action
    action = map_action(rl_action, current_obs)

    # Step environment
    obs, reward, done, info = env.step(action)

    return {
        "state": obs.model_dump(),
        "reward": reward.model_dump() if hasattr(reward, "model_dump") else reward,
        "done": done,
        "info": info,
    }


# ✅ STATE
@app.get("/state")
def state(task: str = "hotspot_prevention"):
    if task not in envs:
        return {"error": f"Unknown task '{task}'"}

    return {"state": envs[task].state()}


# ── LIVE TRAINING ─────────────────────────────────────────────
@app.get("/train-live")
def train_live():
    if training_data["running"]:
        return {"status": "already running"}

    def train_loop():
        training_data["running"] = True

        for episode in range(100):

            obs = train_env.reset()
            state = flatten_state(obs.model_dump())

            total_reward = 0

            for _ in range(100):

                action = train_agent.select_action(state, None)
                action_obj = map_action(action, obs)

                next_obs, reward_obj, done, _ = train_env.step(action_obj)

                state = flatten_state(next_obs.model_dump())
                obs = next_obs

                total_reward += reward_obj.total

                if done:
                    break

            training_data["episode"] = episode
            training_data["reward"] = round(total_reward, 3)

            time.sleep(0.2)

        training_data["running"] = False

    threading.Thread(target=train_loop).start()

    return {"status": "training started"}


# ── LIVE METRICS ──────────────────────────────────────────────
@app.get("/metrics")
def metrics():
    return training_data


# ── COMPARE SYSTEM ────────────────────────────────────────────
@app.get("/compare")
def compare():
    buffer = io.StringIO()
    sys.stdout = buffer

    compare_main()

    sys.stdout = sys.__stdout__

    return {"result": buffer.getvalue()}


# ── HEALTH CHECK ──────────────────────────────────────────────
@app.get("/health")
def health():
    return {
        "status": "ok",
        "tasks": list(envs.keys()),
        "training_running": training_data["running"]
    }