import os
import random
import json
from typing import TypedDict, Annotated, Literal, List, Dict, Any, Tuple
from dotenv import load_dotenv

# Load environment variables
load_dotenv()

from langchain_core.messages import SystemMessage, HumanMessage
from langchain_google_genai import ChatGoogleGenerativeAI
from langgraph.graph import StateGraph, START, END

# ==========================================
# 1. CONSTANTS & TOWN CONFIGURATION
# ==========================================
LOCATIONS = {
    "Home": {"coords": (20, 80), "name": "Oakwood Haven", "color": "hsl(142, 70%, 45%)"},
    "Cafe": {"coords": (80, 20), "name": "Sweet Delights Cafe", "color": "hsl(24, 95%, 60%)"},
    "Office": {"coords": (80, 80), "name": "Apex Tech Office", "color": "hsl(195, 90%, 50%)"},
    "Park": {"coords": (20, 20), "name": "Serenity Park", "color": "hsl(280, 75%, 60%)"},
    "Plaza": {"coords": (50, 50), "name": "Town Plaza", "color": "hsl(0, 0%, 50%)"}
}

AGENT_PROFILES = {
    "Alice": {
        "name": "Alice",
        "avatar_color": "hsl(195, 100%, 45%)",
        "description": "An ambitious software engineer at Apex Tech. Highly logical, loves double espressos, and focuses intensely on coding and AI architecture. Friendly but busy.",
        "base_agenda": {
            "08:00": {"location": "Home", "activity": "Waking up and checking technical blogs over green tea."},
            "09:00": {"location": "Office", "activity": "Coding a stateful multi-agent system at Apex Tech."},
            "12:00": {"location": "Cafe", "activity": "Grabbing a quick double espresso and sandwich at Sweet Delights Cafe."},
            "14:00": {"location": "Office", "activity": "Attending system architecture and code review meetings."},
            "18:00": {"location": "Park", "activity": "Decompressing with a fast-paced jog around Serenity Park."},
            "20:00": {"location": "Home", "activity": "Cooking dinner, reading technical books, and sleeping."}
        }
    },
    "Bob": {
        "name": "Bob",
        "avatar_color": "hsl(24, 100%, 50%)",
        "description": "A freelance novelist and passionate coffee critic. Outgoing, creative, and loves talking to strangers. Spends hours in the Cafe finding inspiration for his next mystery novel.",
        "base_agenda": {
            "08:00": {"location": "Home", "activity": "Drafting outline points in bed while sipping fresh filter coffee."},
            "09:00": {"location": "Cafe", "activity": "Writing the climax of his mystery novel at the corner table of the Cafe."},
            "12:00": {"location": "Cafe", "activity": "Socializing with patrons and critiquing the daily espresso brew."},
            "14:00": {"location": "Park", "activity": "Walking around the lake in Serenity Park seeking creative inspiration."},
            "18:00": {"location": "Cafe", "activity": "Attending the evening creative writing and poetry slam at the Cafe."},
            "20:00": {"location": "Home", "activity": "Reading detective novels, taking notes, and relaxing."}
        }
    },
    "Charlie": {
        "name": "Charlie",
        "avatar_color": "hsl(280, 100%, 65%)",
        "description": "A mindful yoga teacher and wellness coach. Advocates for work-life balance, herbal remedies, and meditation. Calm, empathetic, and loves drinking herbal teas.",
        "base_agenda": {
            "08:00": {"location": "Home", "activity": "Performing morning sun salutations and drinking hot water with lemon."},
            "09:00": {"location": "Park", "activity": "Leading a outdoor morning vinyasa flow class near the park fountain."},
            "12:00": {"location": "Cafe", "activity": "Ordering a matcha green tea latte and checking in on friends at the Cafe."},
            "14:00": {"location": "Park", "activity": "Hosting a group guided meditation session under the big oak tree."},
            "18:00": {"location": "Home", "activity": "Preparing organic vegetable soup and winding down with deep breathing."},
            "20:00": {"location": "Home", "activity": "Reflecting in his gratitude journal and heading to sleep early."}
        }
    }
}

# ==========================================
# 2. STATE DEFINITIONS
# ==========================================
class AgentRecord(TypedDict):
    name: str
    description: str
    avatar_color: str
    location: str          # Current location name (Home, Cafe, Office, Park, Plaza)
    coords: Tuple[int, int]# Current coordinates on 100x100 grid
    waypoints: List[Tuple[int, int]] # Remaining target waypoints to walk through
    destination: str      # Target location name
    activity: str         # Current active description
    agenda: Dict[str, Dict[str, str]] # Map of 'HH:MM' to {'location': str, 'activity': str}
    memories: List[str]    # Chronological history of events/dialogues
    active_chat_with: str # Name of agent currently in conversation with, or None

class SimulationState(TypedDict):
    time: int             # Minutes since midnight (e.g. 480 is 08:00 AM)
    agents: Dict[str, AgentRecord]
    events: List[str]     # Recent system/movement/dialogue logs
    conversations: List[Dict[str, Any]] # Active conversations details
    weather: str
    injected_event: str   # Custom world event to process, if any

# Helper to format simulation time
def minutes_to_time_str(m: int) -> str:
    m = m % 1440
    hrs = m // 60
    mins = m % 60
    ampm = "AM" if hrs < 12 else "PM"
    display_hrs = hrs if hrs <= 12 else hrs - 12
    if display_hrs == 0:
        display_hrs = 12
    return f"{display_hrs:02d}:{mins:02d} {ampm}"

# Helper to parse time string (e.g. '08:00') into minutes
def time_str_to_minutes(s: str) -> int:
    parts = s.split(":")
    return int(parts[0]) * 60 + int(parts[1])

# Initialize LLM
GOOGLE_API_KEY = os.getenv("GOOGLE_API_KEY")
API_KEY_VALID = bool(GOOGLE_API_KEY) and GOOGLE_API_KEY != "your_google_api_key_here"

if API_KEY_VALID:
    try:
        llm = ChatGoogleGenerativeAI(model="gemini-2.5-flash", temperature=0.6)
    except Exception:
        llm = None
else:
    llm = None

# ==========================================
# 3. PATHFINDING & MOVEMENT UTILITIES
# ==========================================
def calculate_waypoints(start_loc: str, end_loc: str) -> List[Tuple[int, int]]:
    """
    Computes a realistic walking path along streets connecting regions via Plaza (50, 50).
    Prevents agents from cutting diagonally across the grassy park or office spaces.
    """
    start_coords = LOCATIONS[start_loc]["coords"]
    end_coords = LOCATIONS[end_loc]["coords"]
    
    if start_loc == end_loc:
        return []
    
    # If they travel between adjacent sectors (sharing coordinates) they move directly.
    # Otherwise, they go from Start -> Plaza (50, 50) -> End.
    if start_coords[0] == end_coords[0] or start_coords[1] == end_coords[1]:
        return [end_coords]
    else:
        return [(50, 50), end_coords]

# ==========================================
# 4. GRAPH NODES LOGIC
# ==========================================

def advance_time_node(state: SimulationState) -> dict:
    """
    Ticks the simulation clock by 15 minutes, checks schedules, and triggers relocation.
    """
    time = state.get("time", 480)
    agents = state.get("agents", {})
    events = []
    
    # Advance time by 15 minutes
    new_time = (time + 15) % 1440
    time_str = minutes_to_time_str(new_time)
    
    # Check each agent's schedule for this minute block
    # Convert new_time back to 'HH:MM' hourly key
    hrs = new_time // 60
    mins = new_time % 60
    # Match on standard checklist schedule hour boundaries: 08:00, 09:00, 12:00, 14:00, 18:00, 20:00
    schedule_key = f"{hrs:02d}:{mins:02d}"
    
    updated_agents = {}
    for name, agent in agents.items():
        agent_copy = dict(agent)
        
        # If agent is currently engaged in conversation, they do not read schedule or move
        if agent_copy.get("active_chat_with"):
            updated_agents[name] = agent_copy
            continue
            
        agenda_block = agent_copy["agenda"].get(schedule_key)
        if agenda_block:
            target_loc = agenda_block["location"]
            target_act = agenda_block["activity"]
            
            # If target location differs from current, set destination and compute path
            if agent_copy["destination"] != target_loc:
                agent_copy["destination"] = target_loc
                agent_copy["activity"] = f"Walking to {LOCATIONS[target_loc]['name']} to {target_act.lower()}"
                agent_copy["waypoints"] = calculate_waypoints(agent_copy["location"], target_loc)
                events.append(f"🚶 {name} packed up and started walking to {LOCATIONS[target_loc]['name']}.")
            else:
                agent_copy["activity"] = target_act
        
        updated_agents[name] = agent_copy
        
    return {
        "time": new_time,
        "agents": updated_agents,
        "events": events
    }

def update_positions_node(state: SimulationState) -> dict:
    """
    Moves agents along their waypoints coordinates (maximum step of 10 units per tick).
    Arrives at targets and transitions their physical status.
    """
    agents = state.get("agents", {})
    events = []
    
    updated_agents = {}
    for name, agent in agents.items():
        agent_copy = dict(agent)
        
        # Skip if static or in dialogue
        if agent_copy.get("active_chat_with") or not agent_copy["waypoints"]:
            # If destination matches current, they are already at destination
            if agent_copy["location"] != agent_copy["destination"] and not agent_copy["waypoints"]:
                agent_copy["location"] = agent_copy["destination"]
                # Resolve active agenda action description
                time_str = minutes_to_time_str(state["time"])
                # Fallback to schedule description
                current_block = None
                for key in sorted(agent_copy["agenda"].keys(), reverse=True):
                    if time_str_to_minutes(key) <= (state["time"] % 1440):
                        current_block = agent_copy["agenda"][key]
                        break
                if not current_block:
                    current_block = list(agent_copy["agenda"].values())[-1]
                agent_copy["activity"] = current_block["activity"]
                events.append(f"📍 {name} arrived at {LOCATIONS[agent_copy['location']]['name']} and began: {agent_copy['activity']}")
            
            updated_agents[name] = agent_copy
            continue
            
        # Move towards next waypoint
        curr_x, curr_y = agent_copy["coords"]
        target_x, target_y = agent_copy["waypoints"][0]
        
        dx = target_x - curr_x
        dy = target_y - curr_y
        dist = (dx**2 + dy**2)**0.5
        
        speed = 10.0  # Units per step
        if dist <= speed:
            # Reached waypoint
            agent_copy["coords"] = (target_x, target_y)
            agent_copy["waypoints"].pop(0)
            
            # If all waypoints cleared, they arrived at destination
            if not agent_copy["waypoints"]:
                agent_copy["location"] = agent_copy["destination"]
                # Set active schedule item
                time_str = minutes_to_time_str(state["time"])
                current_block = None
                for key in sorted(agent_copy["agenda"].keys(), reverse=True):
                    if time_str_to_minutes(key) <= (state["time"] % 1440):
                        current_block = agent_copy["agenda"][key]
                        break
                if not current_block:
                    current_block = list(agent_copy["agenda"].values())[-1]
                agent_copy["activity"] = current_block["activity"]
                events.append(f"📍 {name} arrived at {LOCATIONS[agent_copy['location']]['name']} and began: {agent_copy['activity']}")
            else:
                # Transitioning through a waypoint (e.g. Plaza)
                agent_copy["location"] = "Plaza"
        else:
            # Step linearly towards waypoint
            ratio = speed / dist
            new_x = int(curr_x + dx * ratio)
            new_y = int(curr_y + dy * ratio)
            agent_copy["coords"] = (new_x, new_y)
            agent_copy["location"] = "Plaza"  # Physically on streets
            
        updated_agents[name] = agent_copy
        
    return {
        "agents": updated_agents,
        "events": events
    }


def generate_llm_dialogue(agent_a: Dict[str, Any], agent_b: Dict[str, Any], location_name: str, event_context: str) -> List[Dict[str, str]]:
    """
    Calls Gemini API to generate a creative, contextual, state-aware dialogue between two agents.
    """
    prompt = f"""
Create a highly engaging, realistic, and character-driven dialogue dialogue between two AI agents meeting in a simulation.

Location: {location_name}
Recent World Events/Context: {event_context if event_context else "A calm, pleasant day in Town."}

Agent A Profile:
- Name: {agent_a['name']}
- Personality/Description: {agent_a['description']}
- Current Task/Agenda: {agent_a['activity']}
- Recent Memories: {'; '.join(agent_a['memories'][-3:]) if agent_a['memories'] else "None"}

Agent B Profile:
- Name: {agent_b['name']}
- Personality/Description: {agent_b['description']}
- Current Task/Agenda: {agent_b['activity']}
- Recent Memories: {'; '.join(agent_b['memories'][-3:]) if agent_b['memories'] else "None"}

Generate exactly 3 to 4 turns of interactive conversation (alternating between A and B).
Keep dialogue lines concise (1-2 sentences), highly natural, reflecting their personalities. Bob is enthusiastic and verbose; Alice is tech-focused and structured; Charlie is calm and empathetic.

Output the result STRICTLY as a JSON array of objects with keys "speaker" and "text". Example:
[
  {{"speaker": "Alice", "text": "Hi Bob! Are you drafting your novel here today?"}},
  {{"speaker": "Bob", "text": "Yes, Alice! The espresso is fueling my creative flow today. What are you coding?"}}
]
DO NOT output markdown code blocks. DO NOT output any text other than raw JSON.
"""
    try:
        response = llm.invoke([
            SystemMessage(content="You are the Town Director, managing character dialogues for a state-of-the-art simulation sandbox."),
            HumanMessage(content=prompt)
        ])
        content = response.content.strip()
        # Clean potential markdown wrapping
        if content.startswith("```"):
            lines = content.split("\n")
            if lines[0].startswith("```json") or lines[0].startswith("```"):
                content = "\n".join(lines[1:-1]).strip()
        return json.loads(content)
    except Exception as e:
        print("LLM dialogue error, falling back to rule-based dialog:", e)
        return generate_mock_dialogue(agent_a, agent_b, location_name)


def generate_mock_dialogue(agent_a: Dict[str, Any], agent_b: Dict[str, Any], location_name: str) -> List[Dict[str, str]]:
    """
    Fallback procedural dialogue generator for zero-configuration Mock Mode.
    """
    name_a, name_b = agent_a["name"], agent_b["name"]
    pair = frozenset([name_a, name_b])
    
    if pair == frozenset(["Alice", "Bob"]):
        return [
            {"speaker": "Bob", "text": f"Hey Alice! Taking a screen break? I'm sitting over here at {location_name} working on a thriller climax!"},
            {"speaker": "Alice", "text": "Hey Bob! Yes, needed to refuel my brain cells. I'm building a self-correcting agent graph, and my state loops were overflowing!"},
            {"speaker": "Bob", "text": "Fascinating! Self-correcting agents? That sounds like a sci-fi mystery of its own. Let's grab some coffee together!"},
            {"speaker": "Alice", "text": "Deal! Make mine a double espresso. Tell me how your detective plans to solve the crime!"}
        ]
    elif pair == frozenset(["Alice", "Charlie"]):
        return [
            {"speaker": "Charlie", "text": f"Greetings Alice. I sense a bit of tension in your posture. Have you been coding all morning at {location_name}?"},
            {"speaker": "Alice", "text": "Hi Charlie. Haha, is it that obvious? Yes, debugging threadlocks. My neural nets are a bit tangled today."},
            {"speaker": "Charlie", "text": "Take a deep breath. A quick five-minute mindfulness stretch can compile wonders for your focus!"},
            {"speaker": "Alice", "text": "You're probably right. Let's do a quick breathing pause before I go back to my terminal. Thank you, Charlie!"}
        ]
    elif pair == frozenset(["Bob", "Charlie"]):
        return [
            {"speaker": "Bob", "text": f"Charlie, my friend! Just the mindful guru I needed. I am stuck on a massive plot hole. My detective has no lead!"},
            {"speaker": "Charlie", "text": "Hello Bob. Sometimes the best answers arise when we clear the canvas of the mind. Have you tried a quiet walking meditation in the Park?"},
            {"speaker": "Bob", "text": "An inspiration walk! Of course. Nature is the ultimate plot generator. Want to grab a matcha latte first?"},
            {"speaker": "Charlie", "text": "I would love to. Let's enjoy a calm drink and let the story unfold naturally."}
        ]
    else:
        return [
            {"speaker": name_a, "text": f"Hello {name_b}! Fancy meeting you here at {location_name}."},
            {"speaker": name_b, "text": f"Hi {name_a}! Yes, it's a lovely day to be out here."},
            {"speaker": name_a, "text": "I was just thinking about my schedule. What are you up to?"},
            {"speaker": name_b, "text": "Just enjoying the afternoon! Let's chat more as we walk."}
        ]


def check_interactions_node(state: SimulationState) -> dict:
    """
    Checks for static spatial overlap. If two agents are in the same location and static,
    they trigger a dialogue event and add mutual memories.
    """
    agents = state.get("agents", {})
    events = []
    conversations = []
    
    # Identify candidates at same location (excluding Plaza and moving agents)
    loc_groups = {}
    for name, agent in agents.items():
        if agent["location"] != "Plaza" and not agent["waypoints"] and not agent.get("active_chat_with"):
            loc = agent["location"]
            loc_groups.setdefault(loc, []).append(name)
            
    updated_agents = {name: dict(agent) for name, agent in agents.items()}
    
    # Process interactions for groups of size >= 2
    for loc, names in loc_groups.items():
        if len(names) >= 2:
            # Take the first two agents to converse
            p1, p2 = names[0], names[1]
            
            # Setup active chat states
            updated_agents[p1]["active_chat_with"] = p2
            updated_agents[p2]["active_chat_with"] = p1
            
            # Generate dialogue
            loc_name = LOCATIONS[loc]["name"]
            if llm:
                dialogue = generate_llm_dialogue(updated_agents[p1], updated_agents[p2], loc_name, state.get("injected_event", ""))
            else:
                dialogue = generate_mock_dialogue(updated_agents[p1], updated_agents[p2], loc_name)
                
            # Log dialogue events
            dialogue_text = "\n".join([f"{d['speaker']}: \"{d['text']}\"" for d in dialogue])
            events.append(f"💬 Conversation triggered between {p1} and {p2} at {loc_name}!")
            
            # Save conversations structure
            conversations.append({
                "location": loc_name,
                "agent_a": p1,
                "agent_b": p2,
                "lines": dialogue
            })
            
            # Save memories for each agent
            memory_summary = f"Had a conversation with {p2 if name == p1 else p1} at {loc_name}. Dialogue content: {dialogue[0]['text'][:40]}..."
            updated_agents[p1]["memories"].append(memory_summary)
            updated_agents[p2]["memories"].append(memory_summary)
            
    return {
        "agents": updated_agents,
        "events": events,
        "conversations": conversations
    }

def process_injections_node(state: SimulationState) -> dict:
    """
    Processes custom world events / rumors.
    Uses LLM or smart rule system to revise agent agendas and store memories of the event.
    """
    event_str = state.get("injected_event", "")
    agents = state.get("agents", {})
    events = []
    
    if not event_str:
        return {}
        
    events.append(f"⚡ WORLD EVENT INJECTED: \"{event_str}\"")
    updated_agents = {name: dict(agent) for name, agent in agents.items()}
    
    # Process event effect
    for name, agent in updated_agents.items():
        # Store memory of the rumor/event
        agent["memories"].append(f"Heard news: '{event_str}'")
        
        # Determine schedule alteration
        if llm:
            # Let the LLM intelligently adapt agenda based on event
            prompt = f"""
You are the Mind Planner for {name}.
A significant environmental event or rumor has happened in Town: "{event_str}"

Here is {name}'s character profile:
{agent['description']}

Here is their current daily agenda:
{json.dumps(agent['agenda'])}

Decide how {name} reacts to this event. If it is high importance (e.g. fire, rain, lottery, free items), they should rewrite some of their upcoming agenda blocks to check out the event, run away, or talk about it!
Output the modified agenda STRICTLY as a JSON map of 'HH:MM' to {{'location': 'Home'|'Cafe'|'Office'|'Park', 'activity': 'Action description'}}.
Ensure you preserve or slightly alter the key daily structure. Do not output markdown code blocks. Output ONLY raw JSON.
"""
            try:
                response = llm.invoke([
                    SystemMessage(content="You are an autonomous AI agenda planner."),
                    HumanMessage(content=prompt)
                ])
                content = response.content.strip()
                if content.startswith("```"):
                    lines = content.split("\n")
                    if lines[0].startswith("```json") or lines[0].startswith("```"):
                        content = "\n".join(lines[1:-1]).strip()
                new_agenda = json.loads(content)
                # Basic validation
                if isinstance(new_agenda, dict):
                    # Replace keys that are valid
                    for k, v in new_agenda.items():
                        if isinstance(v, dict) and "location" in v and "activity" in v:
                            agent["agenda"][k] = v
                    events.append(f"🧠 {name}'s mind processed the news and restructured their schedule!")
            except Exception as e:
                print(f"Failed to dynamically revise agenda for {name}:", e)
                
        # Smart rule-based backup for Mock mode reactions
        if not llm or name not in updated_agents:
            e_lower = event_str.lower()
            if "rain" in e_lower or "storm" in e_lower:
                # Everyone goes Home or Cafe, avoids Park
                for k, v in agent["agenda"].items():
                    if v["location"] == "Park":
                        agent["agenda"][k] = {"location": "Cafe", "activity": "Sheltering from the heavy rainstorm and chatting."}
                events.append(f"🧠 {name} decided to avoid the park today due to weather.")
            elif "fire" in e_lower or "danger" in e_lower:
                # Evacuate to Park or Home
                for k, v in agent["agenda"].items():
                    if "office" in e_lower and v["location"] == "Office":
                        agent["agenda"][k] = {"location": "Park", "activity": "Evacuated due to safety alarm."}
                    elif "cafe" in e_lower and v["location"] == "Cafe":
                        agent["agenda"][k] = {"location": "Home", "activity": "Returning home early out of safety."}
                events.append(f"🚨 {name} modified their agenda to stay safe from the danger!")
            elif "free coffee" in e_lower or "free cookies" in e_lower or "cafe sale" in e_lower:
                # Everyone goes to Cafe for lunch/afternoon
                agent["agenda"]["12:00"] = {"location": "Cafe", "activity": "Waiting in a long line to get the free items!"}
                agent["agenda"]["14:00"] = {"location": "Cafe", "activity": "Savoring free coffee/treats and talking about the event."}
                events.append(f"☕ {name} is excited about the Cafe promotion and cleared their schedule!")
                
    return {
        "agents": updated_agents,
        "events": events,
        "injected_event": ""  # Reset event
    }

# ==========================================
# 5. INITIAL STATE CREATION
# ==========================================
def get_initial_state() -> SimulationState:
    agents = {}
    for name, p in AGENT_PROFILES.items():
        start_loc = "Home"
        start_coords = LOCATIONS[start_loc]["coords"]
        agents[name] = {
            "name": name,
            "description": p["description"],
            "avatar_color": p["avatar_color"],
            "location": start_loc,
            "coords": start_coords,
            "waypoints": [],
            "destination": start_loc,
            "activity": p["base_agenda"]["08:00"]["activity"],
            "agenda": dict(p["base_agenda"]),
            "memories": [f"Woke up at Oakwood Haven. Prepared for a beautiful new day."],
            "active_chat_with": None
        }
        
    return {
        "time": 480,  # 08:00 AM
        "agents": agents,
        "events": ["🌅 Good morning! The town of Oakwood Haven is waking up.", "⚙️ Simulation initialized. Current speed set to 1x."],
        "conversations": [],
        "weather": "Sunny and pleasant",
        "injected_event": ""
    }

# ==========================================
# 6. LANGGRAPH ENGINE COMPILATION
# ==========================================
workflow = StateGraph(SimulationState)

workflow.add_node("advance_time", advance_time_node)
workflow.add_node("update_positions", update_positions_node)
workflow.add_node("check_interactions", check_interactions_node)
workflow.add_node("process_injections", process_injections_node)

# Execution sequence
workflow.add_edge(START, "process_injections")
workflow.add_edge("process_injections", "advance_time")
workflow.add_edge("advance_time", "update_positions")
workflow.add_edge("update_positions", "check_interactions")
workflow.add_edge("check_interactions", END)

town_engine = workflow.compile()
