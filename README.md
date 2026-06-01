# 🏘️ Generative Agents "Virtual Town" Sandbox

Welcome to the **Generative Agents Virtual Town Sandbox**! This is a state-of-the-art multi-agent simulation sandbox modeling a small, autonomous community of AI characters (Alice, Bob, and Charlie) going about their daily routines, interacting with each other, and dynamically reacting to environmental events.

The application combines a stateful **LangGraph** engine with a high-performance **Flask** server and a stunning, responsive, **glassmorphic Vanilla HTML5/CSS3/JS frontend dashboard** featuring live vector maps, pathfinding, and interactive dialogues.

---

## 🏗️ Architecture & Simulation Flow

```mermaid
graph TD
  User[Browser Dashboard UI] -->|1. Actions / POST /api/step| Server[Flask API Server]
  Server -->|2. Run Graph Iteration| Engine[LangGraph Engine]
  Engine -->|3. Evaluate Time & Agenda| TimeNode[advance_time_node]
  TimeNode -->|4. Animate Grid Coordinates| MoveNode[update_positions_node]
  MoveNode -->|5. Spatial Overlap Detection| DialogNode[check_interactions_node]
  DialogNode -->|6. Resolve Environmental Events| InjectNode[process_injections_node]
  InjectNode -->|7. Return Updated State| Server
  Server -->|8. Push Render / State JSON| User
```

---

## ✨ Features

1. **Stateful LangGraph Brain**: Orchestrates clock progress, agent target movement pathing, location collision checking (conversations), and rumor consolidation.
2. **Glassmorphic HSL Visual Grid Map**: A breathtaking, responsive, top-down SVG rendering representing:
   - 🏡 **Oakwood Haven (Home)**: Residential cottages for rest.
   - ☕ **Sweet Delights Cafe**: The center for coffee reviews and creative writing.
   - 💻 **Apex Tech Office**: The software engineering lab.
   - 🌳 **Serenity Park**: Recreation, wellness coaching, and walks.
3. **Collision & Dialogue Detection**: Automatically pauses simulation ticks and triggers a floating typed bubble dialog overlay if two agents overlap at the same location.
4. **World Event Injector**: Type events (e.g. *"A sudden rainstorm starts"*, *"The Cafe is giving away free cookies!"*) and watch agents dynamically rewrite their schedules and react to the news.
5. **Zero-Config Smart Mock Mode**: Automatically falls back to high-fidelity procedural scheduling, dialogue generation, and coordinate updates out-of-the-box if no API keys are present.

---

## 🚀 Getting Started

### 1. Setup Environment Credentials
Make sure you are in the project folder:
```bash
cd "d:\Agentic AI\virtual-town"
```
*(Optionally copy the `.env.example` as a guideline, or utilize the pre-configured `.env` containing keys from your workspace.)*

### 2. Start the Application
Install dependencies and launch the Flask server using `uv`:
```bash
uv run python app.py
```

### 3. Open the Dashboard
Once the server starts up, open your web browser and navigate to:
```
http://127.0.0.1:5000
```

---

## 📂 Project Structure

```
d:/Agentic AI/virtual-town/
├── .env                  # API credentials & LangSmith tracing configuration
├── .gitignore            # Git exclusion guidelines
├── README.md             # Project documentation (this file)
├── pyproject.toml        # Declares dependencies (Flask, LangGraph, Gemini, etc.)
├── app.py                # Flask server endpoints & API routing
├── simulation.py         # StateGraph agent brains, logic nodes, and pathfinding
└── templates/
    └── index.html        # Interactive glassmorphic SVG dashboard & SSE handlers
```
