import sys
import os
import json
from flask import Flask, request, jsonify, render_template
from flask_cors import CORS

# Add current folder to path
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

from simulation import town_engine, get_initial_state, minutes_to_time_str, API_KEY_VALID

app = Flask(__name__)
CORS(app)

# Global in-memory state of the town
current_state = get_initial_state()

@app.after_request
def add_header(response):
    """
    Disable browser caching for active development assets.
    """
    response.headers["Cache-Control"] = "no-cache, no-store, must-revalidate, max-age=0"
    response.headers["Pragma"] = "no-cache"
    response.headers["Expires"] = "0"
    return response

# ==========================================
# UI RENDERING
# ==========================================
@app.route("/", methods=["GET"])
def index():
    """
    Serves the dynamic generative town visual dashboard.
    """
    return render_template("index.html")

# ==========================================
# API ENDPOINTS
# ==========================================
@app.route("/api/config", methods=["GET"])
def get_config():
    """
    Returns API key status and simulation characteristics.
    """
    return jsonify({
        "api_key_valid": API_KEY_VALID,
        "mode": "Stateful Gemini Agent Graph" if API_KEY_VALID else "Smart Procedural Mock System"
    })

@app.route("/api/state", methods=["GET"])
def get_state():
    """
    Returns the current full simulation state.
    """
    state_copy = dict(current_state)
    # Add human-friendly clock string to state response
    state_copy["time_str"] = minutes_to_time_str(state_copy["time"])
    return jsonify(state_copy)

@app.route("/api/step", methods=["POST"])
def step_simulation():
    """
    Ticks the simulation forward by executing the LangGraph engine.
    """
    global current_state
    try:
        # Run graph iteration
        result_state = town_engine.invoke(current_state)
        # Update persistent in-memory state
        current_state = result_state
        
        # Add clock layout
        response_data = dict(current_state)
        response_data["time_str"] = minutes_to_time_str(response_data["time"])
        return jsonify(response_data)
    except Exception as e:
        return jsonify({"error": str(e)}), 500

@app.route("/api/inject", methods=["POST"])
def inject_event():
    """
    Injects a custom environmental event or rumor into the town,
    and immediately steps the simulation graph once to process reactions.
    """
    global current_state
    data = request.json or {}
    event_text = data.get("event", "").strip()
    
    if not event_text:
        return jsonify({"error": "Event description cannot be empty."}), 400
        
    try:
        # Set injected event in active state
        current_state["injected_event"] = event_text
        
        # Trigger simulation step immediately to process cognitive reactions
        result_state = town_engine.invoke(current_state)
        current_state = result_state
        
        response_data = dict(current_state)
        response_data["time_str"] = minutes_to_time_str(response_data["time"])
        return jsonify(response_data)
    except Exception as e:
        return jsonify({"error": str(e)}), 500

@app.route("/api/reset", methods=["POST"])
def reset_simulation():
    """
    Resets the simulation to 08:00 AM morning defaults.
    """
    global current_state
    current_state = get_initial_state()
    response_data = dict(current_state)
    response_data["time_str"] = minutes_to_time_str(response_data["time"])
    return jsonify(response_data)


if __name__ == "__main__":
    # Handle console encoding issues on Windows
    if sys.platform.startswith("win"):
        import io
        sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8", errors="replace")
        
    app.run(host="0.0.0.0", port=5000, debug=True)
