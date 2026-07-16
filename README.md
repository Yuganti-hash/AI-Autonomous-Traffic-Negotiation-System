# 🚦 AI Autonomous Traffic Negotiation System
### AI Course Project — VIT Pune

A web-based traffic simulation where vehicles autonomously coordinate at a 4-way
intersection **without traffic signals**, using a **Deep Q-Network (DQN)** agent.

---

## 📁 Project Structure

```
traffic_project/
├── backend/
│   ├── main.py          ← FastAPI server (entry point)
│   ├── simulation.py    ← 4-way intersection simulation engine
│   └── dqn_agent.py     ← Deep Q-Network AI agent
├── frontend/
│   └── index.html       ← Full UI (canvas + charts + controls)
├── requirements.txt
└── README.md
```

---

## ⚙️ Setup & Run

### 1. Install dependencies
```bash
pip install -r requirements.txt
```

### 2. Start the server
```bash
cd backend
python main.py
```

### 3. Open in browser
```
http://localhost:8000/
```

---

## 🤖 How It Works

### DQN Agent
- **State (6D):** [distance_to_intersection, speed, lane_position,
  nearest_front_dist, perpendicular_occupancy, environment_condition]
- **Actions (3):** 0=Stop | 1=Slow Down | 2=Move Forward
- **Reward:** +20 safe crossing | -50 collision | -5 long wait | +0.5 efficient move
- **Training:** Experience replay (5000 buffer), target network (synced every 200 steps)
- **Exploration:** ε starts at 1.0, decays to 0.05 over training

### Traffic Simulation
- 4-way intersection, one lane per direction
- Vehicles spawn from all 4 sides (N/S/E/W)
- **12% chance** of emergency/priority vehicle (ambulance)
- Priority vehicles always move; others yield automatically
- Geometry-based collision detection (perpendicular vehicles within 34px)

### Environment Modes
| Mode   | Speed Factor | Effect                        |
|--------|-------------|-------------------------------|
| Normal | 100%        | Baseline                      |
| Rain   | 65%         | Slower vehicles, delayed react|
| Fog    | 50%         | Very cautious driving         |

---

## 🎛️ UI Controls

| Control          | Description                                   |
|------------------|-----------------------------------------------|
| START / PAUSE    | Begin or pause the simulation                 |
| RESET SIM        | Clear vehicles, keep trained agent            |
| RESET + AGENT    | Full restart (simulation + DQN weights)       |
| Speed Slider     | Control simulation step interval (20–400ms)  |
| Environment Btns | Switch Normal / Rain / Fog                    |

---

## 📊 Metrics Tracked
- **Successful Crossings** — vehicles that safely passed intersection
- **Collision Count** — number of perpendicular collision events
- **Epsilon (ε)** — exploration rate (decreases as agent learns)
- **Loss** — DQN training loss per step
- **Reward History** — rolling reward over last 200 steps
- **Episode Performance** — average reward per 200-step episode

---

## 🛠️ Tech Stack
| Layer     | Technology               |
|-----------|--------------------------|
| Frontend  | HTML5, CSS3, JavaScript (Canvas API) |
| Charts    | Chart.js 4.x             |
| Backend   | Python 3.10+, FastAPI    |
| AI        | PyTorch (DQN)            |
| Server    | Uvicorn (ASGI)           |

---

## 🔑 Key Files

### `dqn_agent.py`
Implements the DQN with:
- `DQNNetwork`: 3-layer MLP (128→64→3)
- Experience replay buffer (deque, maxlen=5000)
- Separate target network updated every 200 training steps
- Gradient clipping for training stability

### `simulation.py`
- `Vehicle`: position (progress 0→1), speed, direction, priority flag
- `TrafficSimulation`: spawning, state extraction, action application, collision detection, reward computation
- Geometry: canvas 600×600, intersection at x∈[250,350], y∈[250,350]

### `main.py`
FastAPI endpoints: `/step`, `/reset`, `/reset_agent`, `/set_environment`, `/stats`, `/health`

---

## 📈 Expected Learning Curve
- **Steps 0–1000:** High collisions (random exploration, ε≈1.0)
- **Steps 1000–5000:** Agent learns to slow down near intersection
- **Steps 5000+:** Efficient negotiation, very few collisions

---

*VIT Pune — Artificial Intelligence Course Project*
