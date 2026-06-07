import os

# SSLKEYLOGFILE (often set by proxy/debug tools) can point at an unwritable path
# and crash aiohttp/ssl on startup.
os.environ.pop("SSLKEYLOGFILE", None)

from contextlib import asynccontextmanager
from pathlib import Path
from fastapi import FastAPI
from pydantic import BaseModel
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from dotenv import load_dotenv
from langchain_anthropic import ChatAnthropic
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder
from langchain_core.messages import HumanMessage, AIMessage
from langchain_classic.agents import create_tool_calling_agent, AgentExecutor
from tools import PLANNING_TOOLS, DAY_OF_TOOLS, fetch_brighton_events, format_events_reply, infer_event_when, wants_brighton_events
from scenarios import day_of as day_of_scenario

load_dotenv()

CHAT_TYPES = ("group", "hangout", "day_of")

# --- 3. GLOBAL STATE (Session Memory) ---
chat_history = []
script_step = 0
opening_reply = ""
active_chat_type = "hangout"
active_poll: dict | None = None
chats: list[dict] = []
HANGOUT_MEMBERS = ["Lucas", "Sally"]
HANGOUT_AGENT = "Planning Agent"
GROUP_SEED = [
    ("Lucas", "Hey everyone!"),
    ("Sally", "Hi! 👋"),
]
dummy_script = [
    [("Lucas", "Yeah I'm down for that"), ("Sally", "Happy to go there")],
    [("Lucas", "should be able to do then!"), ("Sally", "no i'm afraid I can't do then")],
    [("Lucas", "Tuesday, Thursday, Friday"), ("Sally", "Tuesday Wednesday Saturday")],
    [("Lucas", "I also come from London"), ("Sally", "I'm coming from London")],
    [("Lucas", "I was thinking of going for a chill vibe"), ("Sally", "Yeah Ok")]
]

def build_opening_message() -> str:
    return "What destination city or area are you thinking for the hangout?"

def reset_hangout_session() -> None:
    global opening_reply, chat_history, script_step, active_chat_type
    active_chat_type = "hangout"
    opening_reply = build_opening_message()
    chat_history = [AIMessage(content=opening_reply)]
    script_step = 0

def reset_day_of_session() -> None:
    global opening_reply, chat_history, script_step, active_chat_type, active_poll
    active_chat_type = "day_of"
    opening_reply = day_of_scenario.OPENING_MESSAGE
    chat_history = [AIMessage(content=opening_reply)]
    script_step = 0
    active_poll = None

def reset_group_session() -> None:
    global opening_reply, chat_history, script_step, active_chat_type
    active_chat_type = "group"
    opening_reply = ""
    chat_history = []
    script_step = 0

@asynccontextmanager
async def lifespan(app: FastAPI):
    global opening_reply, chat_history, script_step, chats, active_chat_type
    opening_reply = build_opening_message()
    chat_history = []
    script_step = 0
    chats = []
    active_chat_type = "hangout"
    yield

# --- 1. SETUP FASTAPI ---
app = FastAPI(lifespan=lifespan)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"], # Allows your vibecoded frontend to connect
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# --- 2. SETUP LANGCHAIN ---
class HangoutPlan(BaseModel):
    location: str
    date: str
    where_to_meet: str
    meetup_time: str
    vibe: str
    activities: list[str]
    group_size: str
    sources: list[str]

llm = ChatAnthropic(model="claude-opus-4-1") # Fixed model name to a standard one

prompt = ChatPromptTemplate.from_messages([
    ("system", 
    """You are a hangout planning assistant that helps groups find amazing places to go and activities to do together.
            
            Follow these steps sequentially in conversation if it is a planning groupchat:
            1. Ask the user for the DESTINATION city or area they want to travel to for the hangout 
            2. Ask when they want to meet and call get_weather for their destination and date before replying. If not everyone can make the day then ask
            which days of the week everyone is free if you still can't agree on a date only then look at next week
            3. Ask which DEPARTURE CITY they are coming from and suggest a major terminal
            5. Ask for the vibe of their hangout (e.g., relaxed, active, chill).
           
            7. Suggest activities at the destination based on the vibe, and what is currently trending.
            
            CRITICAL: Ask one question at a time. Do not jump ahead. I also don't want any extra follow up questions or confirmations just move to the next question 
            and plan your response based on the dummy script
            Once all criteria are met, present the summary details and explicitly ask the user: 'Are you sure you want to finalize this plan?'
            
            If the groupchat is on the day of the hangout then follow these steps:
            1. Ask the user how they are doing and if they want any last minute suggestions
            2. Ask the user if they are planning to eat and suggest a place to eat based on all messages read by other users
            3. suggest live activities going on in the area and ask if they want to attend any

            
            """
    ),
    MessagesPlaceholder(variable_name="chat_history"),
    ("human", "{query}"),
    MessagesPlaceholder(variable_name="agent_scratchpad"),
])

agent = create_tool_calling_agent(llm=llm, prompt=prompt, tools=PLANNING_TOOLS)
agent_executor = AgentExecutor(agent=agent, tools=PLANNING_TOOLS, verbose=False)
day_of_agent_executor = day_of_scenario.build_agent_executor(llm, DAY_OF_TOOLS)

def extract_agent_text(output) -> str:
    if isinstance(output, str):
        return output
    if isinstance(output, list):
        parts = []
        for block in output:
            if isinstance(block, dict) and block.get("text"):
                parts.append(block["text"])
            elif isinstance(block, str):
                parts.append(block)
        if parts:
            return "\n".join(parts)
    return str(output)

def run_agent_turn(
    user_input: str,
    script: list,
    executor: AgentExecutor,
    *,
    allow_finalize: bool = True,
    skip_script: bool = False,
) -> dict:
    global script_step, chat_history

    if allow_finalize and should_finalize(user_input):
        chat_history.append(HumanMessage(content=user_input, name="You"))
        try:
            plan = extract_final_plan()
            print("Final plan:", plan)
            return {"reply": "", "group_reactions": [], "final_plan": plan}
        except Exception as e:
            return {"reply": f"Parsing failed: {e}", "group_reactions": []}

    combined_query = f"You: {user_input}\n"
    chat_history.append(HumanMessage(content=user_input, name="You"))

    group_reactions = []
    if not skip_script and script_step < len(script):
        for sender, text in script[script_step]:
            combined_query += f"{sender}: {text}\n"
            chat_history.append(HumanMessage(content=text, name=sender))
            group_reactions.append({"sender": sender, "text": text})
        script_step += 1

    try:
        raw_response = executor.invoke({
            "query": combined_query,
            "chat_history": chat_history,
        })
        agent_output = extract_agent_text(raw_response["output"])
        chat_history.append(AIMessage(content=agent_output))
    except Exception as e:
        agent_output = f"Sorry, I hit an error while planning: {e}"

    if allow_finalize and looks_like_confirmed_plan(agent_output):
        try:
            plan = extract_final_plan()
            print("Final plan:", plan)
            return {"reply": "", "group_reactions": group_reactions, "final_plan": plan}
        except Exception as e:
            print("Plan extraction failed:", e)

    return {"reply": agent_output, "group_reactions": group_reactions}


def _build_events_response(user_input: str, on_events_step: bool) -> dict:
    """Fetch real Eventbrite listings without calling the LLM (avoids hallucinations)."""
    global script_step, chat_history

    chat_history.append(HumanMessage(content=user_input, name="You"))
    group_reactions = []

    if on_events_step and script_step < len(day_of_scenario.DUMMY_SCRIPT):
        for sender, text in day_of_scenario.DUMMY_SCRIPT[script_step]:
            chat_history.append(HumanMessage(content=text, name=sender))
            group_reactions.append({"sender": sender, "text": text})
        script_step += 1

    when = infer_event_when(user_input, events_script_step=on_events_step)
    payload = fetch_brighton_events(user_input, when)
    events = payload.get("events") or []
    reply = format_events_reply(events, when=when)
    chat_history.append(AIMessage(content=reply))

    return {
        "reply": reply,
        "group_reactions": group_reactions,
        "events": events,
        "event_source": payload.get("source"),
        "chat_type": "day_of",
    }


def create_food_poll() -> dict:
    global active_poll
    cfg = day_of_scenario.FOOD_POLL
    active_poll = {
        "id": cfg["id"],
        "question": cfg["question"],
        "options": [dict(o) for o in cfg["options"]],
        "votes": {},
        "dummy_votes": dict(cfg["dummy_votes"]),
        "status": "open",
    }
    return serialize_poll(active_poll)


def serialize_poll(poll: dict) -> dict:
    counts = {opt["id"]: 0 for opt in poll["options"]}
    for option_id in poll.get("votes", {}).values():
        if option_id in counts:
            counts[option_id] += 1
    winner = poll.get("winner")
    return {
        "id": poll["id"],
        "question": poll["question"],
        "options": poll["options"],
        "votes": dict(poll.get("votes", {})),
        "counts": counts,
        "status": poll.get("status", "open"),
        "winner": winner,
        "total_voters": len(poll.get("votes", {})),
    }


def option_label(poll: dict, option_id: str) -> str:
    for opt in poll["options"]:
        if opt["id"] == option_id:
            return opt["label"]
    return option_id


def compute_poll_winner(poll: dict) -> dict:
    counts = {opt["id"]: 0 for opt in poll["options"]}
    for option_id in poll["votes"].values():
        if option_id in counts:
            counts[option_id] += 1
    max_count = max(counts.values()) if counts else 0
    top_ids = [oid for oid, c in counts.items() if c == max_count]
    winner_id = top_ids[0]
    if len(top_ids) > 1 and poll["votes"].get("You") in top_ids:
        winner_id = poll["votes"]["You"]
    return {"option_id": winner_id, "label": option_label(poll, winner_id), "votes": counts[winner_id]}


def run_day_of_turn(user_input: str) -> dict:
    global script_step, active_poll

    step_before = script_step
    poll_blocks_script = active_poll is not None and active_poll.get("status") == "open"
    on_events_step = step_before == day_of_scenario.EVENTS_SCRIPT_STEP

    if wants_brighton_events(user_input, events_script_step=on_events_step) and not poll_blocks_script:
        return _build_events_response(user_input, on_events_step)

    result = run_agent_turn(
        user_input,
        day_of_scenario.DUMMY_SCRIPT,
        day_of_agent_executor,
        allow_finalize=False,
        skip_script=poll_blocks_script,
    )

    if poll_blocks_script:
        result["chat_type"] = "day_of"
        return result

    if (
        step_before == day_of_scenario.FOOD_POLL_STEP
        and active_poll is None
        and result.get("group_reactions")
    ):
        result["poll"] = create_food_poll()
        if result.get("reply"):
            result["reply"] = (
                f"{result['reply'].rstrip()}\n\nLooks like you're split on food — vote below!"
            )

    result["chat_type"] = "day_of"
    return result


def apply_dummy_poll_votes() -> list[dict]:
    global active_poll
    if not active_poll:
        return []

    events = []
    for voter, option_id in active_poll["dummy_votes"].items():
        if voter not in active_poll["votes"]:
            active_poll["votes"][voter] = option_id
            events.append({"sender": voter, "option_id": option_id})
    return events

# --- 4. API ENDPOINTS ---
ROOT_DIR = Path(__file__).parent

class UserMessage(BaseModel):
    message: str
    chat_type: str | None = None

class SessionRequest(BaseModel):
    type: str
    reset: bool = False

class HangoutCreateRequest(BaseModel):
    name: str = "Weekend Plans"

class ChatCreateRequest(BaseModel):
    name: str = "Weekend Plans"
    type: str = "hangout"


class PollVoteRequest(BaseModel):
    option_id: str
    chat_type: str | None = None

@app.get("/")
async def serve_chat_ui():
    return FileResponse(ROOT_DIR / "index.html")

@app.get("/hangouts")
async def list_hangouts():
    return {"hangouts": chats, "chats": chats}

@app.get("/chats")
async def list_chats():
    return {"chats": chats}

@app.post("/chat/create")
async def create_chat(req: ChatCreateRequest):
    global chats
    chat_type = req.type if req.type in CHAT_TYPES else "hangout"
    default_names = {
        "group": "Group Chat",
        "hangout": "Weekend Plans",
        "day_of": day_of_scenario.DEFAULT_CHAT_NAME,
    }
    name = req.name.strip() or default_names[chat_type]

    if chat_type == "group":
        reset_group_session()
        seed_messages = [{"sender": s, "text": t} for s, t in GROUP_SEED]
        chat = {
            "id": f"group_{len(chats) + 1}",
            "name": name,
            "type": "group",
            "participants": ["You", *HANGOUT_MEMBERS],
            "members": HANGOUT_MEMBERS,
            "preview": seed_messages[-1]["text"] if seed_messages else "Say hi to the group",
        }
        chats.insert(0, chat)
        return {
            "chat": chat,
            "welcome": "",
            "seed_messages": seed_messages,
            "chat_type": "group",
        }

    if chat_type == "day_of":
        reset_day_of_session()
        chat = {
            "id": f"dayof_{len(chats) + 1}",
            "name": name,
            "type": "day_of",
            "participants": ["You", *HANGOUT_MEMBERS, HANGOUT_AGENT],
            "members": HANGOUT_MEMBERS,
            "agent": HANGOUT_AGENT,
            "preview": opening_reply,
        }
        chats.insert(0, chat)
        return {
            "chat": chat,
            "welcome": opening_reply,
            "seed_messages": [],
            "chat_type": "day_of",
        }

    reset_hangout_session()
    chat = {
        "id": f"hangout_{len(chats) + 1}",
        "name": name,
        "type": "hangout",
        "participants": ["You", *HANGOUT_MEMBERS, HANGOUT_AGENT],
        "members": HANGOUT_MEMBERS,
        "agent": HANGOUT_AGENT,
        "preview": opening_reply,
    }
    chats.insert(0, chat)
    return {
        "chat": chat,
        "welcome": opening_reply,
        "seed_messages": [],
        "chat_type": "hangout",
    }

@app.post("/hangout/create")
async def create_hangout(req: HangoutCreateRequest):
    result = await create_chat(ChatCreateRequest(name=req.name, type="hangout"))
    return {"hangout": result["chat"], "welcome": result["welcome"]}

@app.get("/chat/welcome")
async def get_welcome_message():
    if active_chat_type == "group":
        return {"reply": "", "group_reactions": [], "chat_type": "group"}
    if active_chat_type == "day_of":
        if not chat_history:
            reset_day_of_session()
        return {"reply": opening_reply, "group_reactions": [], "chat_type": "day_of"}
    if not chat_history:
        reset_hangout_session()
    return {"reply": opening_reply, "group_reactions": [], "chat_type": "hangout"}

@app.post("/chat/session")
async def activate_session(req: SessionRequest):
    global active_chat_type
    if req.type not in CHAT_TYPES:
        return {"chat_type": active_chat_type}
    if req.reset:
        if req.type == "group":
            reset_group_session()
        elif req.type == "day_of":
            reset_day_of_session()
        else:
            reset_hangout_session()
    else:
        active_chat_type = req.type
    return {"chat_type": active_chat_type}

def extract_final_plan() -> dict:
    structured_llm = llm.with_structured_output(HangoutPlan)
    history_text = "\n".join([f"{msg.type}: {msg.content}" for msg in chat_history])
    structured_response = structured_llm.invoke(
        f"Extract the finalized hangout details from this conversation:\n{history_text}"
    )
    return structured_response.model_dump()

def agent_asked_to_finalize() -> bool:
    for msg in reversed(chat_history):
        if isinstance(msg, AIMessage):
            content = msg.content if isinstance(msg.content, str) else str(msg.content)
            lower = content.lower()
            return "finalize" in lower or "finalise" in lower
        break
    return False

def is_affirmative(message: str) -> bool:
    normalized = message.lower().strip()
    if normalized in {"finalize", "finalise"}:
        return True
    words = ("yes", "yeah", "yep", "yup", "confirm", "sure", "ok", "okay", "happy")
    return any(
        normalized == word
        or normalized.startswith(f"{word} ")
        or normalized.startswith(f"{word}!")
        or normalized.startswith(f"{word},")
        for word in words
    )

def should_finalize(message: str) -> bool:
    normalized = message.lower().strip()
    if normalized in {"finalize", "finalise"}:
        return True
    return is_affirmative(message) and agent_asked_to_finalize()

def looks_like_confirmed_plan(text: str) -> bool:
    lower = text.lower()
    if "are you sure you want to finalize" in lower:
        return False
    return any(
        phrase in lower
        for phrase in (
            "plan is finalized",
            "plan is now finalized",
            "final plan confirmed",
            "hangout plan is finalized",
            "your trip is confirmed",
        )
    ) or ("finalized" in lower and "confirmed" in lower)

@app.post("/chat")
async def chat_endpoint(req: UserMessage):
    global script_step, chat_history, active_chat_type
    
    user_input = req.message

    if req.chat_type in CHAT_TYPES:
        active_chat_type = req.chat_type

    if active_chat_type == "group":
        chat_history.append(HumanMessage(content=user_input, name="You"))
        return {"reply": "", "group_reactions": [], "chat_type": "group"}

    if active_chat_type == "day_of":
        return run_day_of_turn(user_input)

    result = run_agent_turn(
        user_input,
        dummy_script,
        agent_executor,
        allow_finalize=True,
    )
    result["chat_type"] = "hangout"
    return result


@app.post("/chat/poll/vote")
async def vote_poll(req: PollVoteRequest):
    global active_poll, script_step, chat_history, active_chat_type

    if req.chat_type in CHAT_TYPES:
        active_chat_type = req.chat_type

    if active_chat_type != "day_of" or not active_poll or active_poll.get("status") != "open":
        return {"error": "No open poll", "poll": serialize_poll(active_poll) if active_poll else None}

    valid_ids = {opt["id"] for opt in active_poll["options"]}
    if req.option_id not in valid_ids:
        return {"error": "Invalid option", "poll": serialize_poll(active_poll)}

    if "You" in active_poll["votes"]:
        return {"poll": serialize_poll(active_poll), "already_voted": True}

    active_poll["votes"]["You"] = req.option_id
    dummy_events = apply_dummy_poll_votes()
    active_poll["status"] = "closed"
    active_poll["winner"] = compute_poll_winner(active_poll)

    winner_label = active_poll["winner"]["label"]
    cfg = day_of_scenario.FOOD_POLL
    post_reactions = [{"sender": s, "text": t} for s, t in day_of_scenario.POST_VOTE_REACTIONS]
    agent_reply = cfg["agent_reply_template"].format(winner=winner_label)

    for sender, text in day_of_scenario.POST_VOTE_REACTIONS:
        chat_history.append(HumanMessage(content=text, name=sender))
    chat_history.append(
        HumanMessage(content=f"Poll result: {winner_label} won the food vote.", name="Planning Agent")
    )
    chat_history.append(AIMessage(content=agent_reply))

    # Food poll replaces the old agreement script beat; next message uses events step.
    script_step = day_of_scenario.EVENTS_SCRIPT_STEP

    return {
        "poll": serialize_poll(active_poll),
        "dummy_vote_events": dummy_events,
        "post_vote_reactions": post_reactions,
        "agent_reply": agent_reply,
        "chat_type": "day_of",
    }