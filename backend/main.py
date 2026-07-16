"""
Autonomous Traffic Negotiation System - FastAPI Backend
Run with: python main.py  (or uvicorn main:app --reload)
"""

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles
from fastapi.responses import FileResponse
from pydantic import BaseModel
import uvicorn
import os

from simulation import TrafficSimulation
from dqn_agent import DQNAgent

# ─────────────────────────────────────────────
#  App & Middleware
# ─────────────────────────────────────────────
app = FastAPI(title="AI Traffic Negotiation System", version="1.0.0")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

# ─────────────────────────────────────────────
#  Singleton simulation & agent
# ─────────────────────────────────────────────
sim   = TrafficSimulation()
agent = DQNAgent(state_size=8, action_size=2)


# ─────────────────────────────────────────────
#  Request Models
# ─────────────────────────────────────────────
class EnvironmentRequest(BaseModel):
    environment: str   # "normal" | "rain" | "fog"


# ─────────────────────────────────────────────
#  API Endpoints
# ─────────────────────────────────────────────

@app.get("/step")
def step():
    """Advance simulation by one step; returns full state for rendering."""
    result = sim.step(agent)
    result.update(agent.get_info())
    return result


@app.post("/reset")
def reset():
    """Reset simulation (keeps trained agent weights)."""
    sim.reset()
    return {"status": "reset", "message": "Simulation reset. Agent memory preserved."}


@app.post("/reset_agent")
def reset_agent():
    """Full reset: simulation + agent (restart training from scratch)."""
    global agent
    sim.reset()
    agent = DQNAgent(state_size=8, action_size=2)
    return {"status": "full_reset", "message": "Simulation and agent fully reset."}


@app.post("/set_environment")
def set_environment(req: EnvironmentRequest):
    """Change weather / environment condition."""
    if req.environment not in ("normal", "rain", "fog"):
        raise HTTPException(status_code=400, detail="Invalid environment. Use: normal, rain, fog")
    sim.set_environment(req.environment)
    return {"status": "ok", "environment": req.environment}


@app.get("/stats")
def get_stats():
    """Extended statistics for the sidebar."""
    stats = sim.get_stats()
    stats.update(agent.get_info())
    return stats


@app.get("/health")
def health():
    return {"status": "running", "step": sim.step_count}


# ─────────────────────────────────────────────
#  Serve frontend
# ─────────────────────────────────────────────
FRONTEND_DIR = os.path.join(os.path.dirname(__file__), "..", "frontend")

if os.path.isdir(FRONTEND_DIR):
    app.mount("/static", StaticFiles(directory=FRONTEND_DIR), name="static")

    @app.get("/")
    def index():
        return FileResponse(os.path.join(FRONTEND_DIR, "index.html"))


# ─────────────────────────────────────────────
#  Entry Point
# ─────────────────────────────────────────────
if __name__ == "__main__":
    print("\n" + "="*55)
    print("  AI Traffic Negotiation System")
    print("  Backend:  http://localhost:8000")
    print("  Frontend: http://localhost:8000/")
    print("="*55 + "\n")
    uvicorn.run(app, host="0.0.0.0", port=8000, log_level="warning")
