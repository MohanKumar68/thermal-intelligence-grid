# 🌡️ Thermal Intelligence Grid

**An OpenEnv-compliant AI environment for intelligent data center thermal management.**

This project simulates a real-world data center where an AI agent learns to optimize cooling, workload placement, and energy efficiency using reinforcement learning and LLM-driven policies.

---

# 🚀 Problem Statement

Data centers consume massive energy, with ~40% used for cooling.  
Operators must continuously balance:

- Preventing overheating (hotspots)
- Minimizing energy consumption (PUE)
- Maintaining performance under failures

This project builds an AI system that learns to make these decisions autonomously.

---

# 🧠 Solution Overview

We designed a custom OpenEnv environment where an AI agent:

- Allocates workloads to racks
- Controls cooling fan speeds
- Handles failures (cooling outages)
- Optimizes energy usage and safety simultaneously

---

# ⚙️ Environment Details

| Property         | Value |
|-----------------|-------|
| Racks            | 10 |
| Episode length   | 100 steps |
| Actions per step | Workload placement + fan control |
| Reward           | Dense (0.0 → 1.0) |
| Tasks            | 3 (easy → hard) |

---

# 📊 Observation Space

- `rack_temps`: Temperature per rack (25–100°C)
- `rack_power`: Normalized power (0–1)
- `fan_speed`: Cooling level (0.1–1.0)
- `pending_workloads`: Queue of jobs
- `step_count`: Current timestep
- `cooling_failed`: Failure signal (Task 3)

---

# 🎮 Action Space

- `workload_id`: Select workload or skip
- `target_rack`: Assign to rack (0–9)
- `fan_speed`: Cooling control (0.1–1.0)

---

# 🎯 Reward Function

Dense reward (0–1 range):

Reward = energy + safety + performance + smoothness

| Component | Purpose |
|----------|--------|
| Energy | Minimize power usage (PUE) |
| Safety | Avoid overheating (>75°C penalty) |
| Performance | Process workloads efficiently |
| Smoothness | Avoid hotspots |

---

# 🧪 Tasks (Graded)

## 1. Hotspot Prevention (Easy)
- Keep all racks below 75°C  
- Score = % safe steps  

## 2. PUE Optimization (Medium)
- Optimize energy efficiency  
- Maintain workload throughput  

## 3. Cascade Recovery (Hard)
- Handle cooling failure  
- Prevent critical overheating  

---

# 🤖 AI System

### 🔹 Reinforcement Learning (PPO)
- Learns optimal cooling + scheduling policy  
- Stable training with normalized rewards  

### 🔹 LLM-based Agent
- Uses OpenAI API for decision-making  
- Integrated via `inference.py`  

---

# 📈 Results

| Task | Score |
|------|------|
| Hotspot Prevention | ~0.76 |
| PUE Optimization | ~0.44 |
| Cascade Recovery | ~0.30 |
| **Final Score** | **~0.50** |

---

# ⚖️ Comparison (Key Feature 🔥)

We compare:

- Baseline (rule-based)
- AI agent

Example:

Baseline Reward: -0.94  
AI Reward:       -0.81  
Improvement:     +0.13  

👉 Shows real measurable improvement

---

# 🌐 Features

- ✅ OpenEnv-compliant environment  
- ✅ FastAPI backend (step/reset/state)  
- ✅ RL training system (train.py)  
- ✅ AI vs baseline comparison  
- ✅ Real-time dashboard (UI)  
- ✅ Docker + Hugging Face deployment  

---

# 🧪 How to Run

## 🔹 Local

pip install -r requirements.txt  
uvicorn app:app --reload  

Open:  
http://localhost:8000/

---

## 🔹 Inference (Evaluation)

python inference.py  

---

## 🔹 Training

python train.py  

---

## 🔹 Compare AI vs Baseline

python compare.py  

---

# 🐳 Docker

docker build -t thermal-grid .  
docker run -p 8000:8000 -e OPENAI_API_KEY=your_key thermal-grid  

---

# 🤗 Hugging Face Deployment

1. Create Space (Docker)  
2. Upload repo  
3. Add secrets:  
   - OPENAI_API_KEY  
   - HF_TOKEN  
4. App auto-deploys  

---

# 📂 Project Structure

thermal-intelligence-grid/  
├── env/  
├── agent/  
├── tasks/  
├── utils/  
├── app.py  
├── train.py  
├── compare.py  
├── inference.py  
├── openenv.yaml  
├── Dockerfile  
├── requirements.txt  

---

# 🏆 Why This Project Stands Out

- Real-world industrial problem  
- Reinforcement learning + LLM hybrid system  
- Measurable improvement vs baseline  
- Fully deployable AI system  
- Interactive UI + live training  

---

# 🎯 Conclusion

This project demonstrates how AI can optimize complex infrastructure systems like data centers, balancing safety, efficiency, and performance in real time.

---

# 📌 License

MIT License