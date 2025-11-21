from __future__ import annotations

from enum import Enum
from typing import List, Dict, Any, Optional
from datetime import datetime, timezone
from fastapi import FastAPI
from pydantic import BaseModel, Field
import uuid

# =========================
# Enums & Pydantic Models
# =========================

class Mode(str, Enum):
    NORMAL = "normal"
    CBT = "CBT"


class MessageRole(str, Enum):
    USER = "user"
    BOT = "bot"
    SYSTEM = "system"


class Message(BaseModel):
    role: MessageRole
    content: str
    timestamp: datetime = Field(default_factory=lambda: datetime.now(timezone.utc))


class SessionState(BaseModel):
    session_id: str
    mode: Mode = Mode.NORMAL
    history: List[Message] = Field(default_factory=list)
    temp_memory: Dict[str, Any] = Field(default_factory=dict)
    updated_at: datetime = Field(default_factory=lambda: datetime.now(timezone.utc))

    def add_message(self, role: MessageRole, content: str, max_history: int = 20) -> None:
        """Append a message and trim history to last `max_history` messages."""
        self.history.append(Message(role=role, content=content))
        if len(self.history) > max_history:
            self.history = self.history[-max_history:]
        self.updated_at = datetime.now(timezone.utc)

    def set_mode(self, mode: Mode) -> None:
        self.mode = mode
        self.updated_at = datetime.now(timezone.utc)

    def update_temp_memory(self, data: Dict[str, Any]) -> None:
        self.temp_memory.update(data)
        self.updated_at = datetime.now(timezone.utc)


# =========================
# Session Store (In-memory)
# =========================

class SessionStore:
    """
    In-memory session store.
    Perfect for hackathons: simple & fast.
    """

    def __init__(self, max_history: int = 20):
        self._sessions: Dict[str, SessionState] = {}
        self.max_history = max_history

    def create_session(self, session_id: Optional[str] = None) -> SessionState:
        if session_id is None:
            session_id = str(uuid.uuid4())
        session = SessionState(session_id=session_id)
        self._sessions[session_id] = session
        return session

    def get_session(self, session_id: str) -> SessionState:
        if session_id not in self._sessions:
            # Auto-create if not present
            return self.create_session(session_id=session_id)
        return self._sessions[session_id]

    def add_message(self, session_id: str, role: MessageRole, content: str) -> SessionState:
        session = self.get_session(session_id)
        session.add_message(role=role, content=content, max_history=self.max_history)
        return session

    def set_mode(self, session_id: str, mode: Mode) -> SessionState:
        session = self.get_session(session_id)
        session.set_mode(mode)
        return session

    def update_temp_memory(self, session_id: str, data: Dict[str, Any]) -> SessionState:
        session = self.get_session(session_id)
        session.update_temp_memory(data)
        return session

    def list_sessions(self) -> List[SessionState]:
        return list(self._sessions.values())


# =========================
# FastAPI App
# =========================

app = FastAPI(title="Therapy Chatbot Backend - Session Management")

session_store = SessionStore(max_history=20)


# --------- Request / Response Schemas ---------

class ChatRequest(BaseModel):
    session_id: Optional[str] = None          # Frontend can send this, or we’ll generate one
    message: str
    mode: Optional[Mode] = None               # Optional mode change per request
    metadata: Optional[Dict[str, Any]] = None # Optional: mood, topic, name, etc.


class ChatResponse(BaseModel):
    session_id: str
    reply: str
    mode: Mode
    history: List[Message]
    temp_memory: Dict[str, Any]


class ModeUpdateRequest(BaseModel):
    session_id: str
    mode: Mode


class TempMemoryUpdateRequest(BaseModel):
    session_id: str
    data: Dict[str, Any]


# =========================
# Reply Logic (you can improve later)
# =========================

def generate_bot_reply(session: SessionState, user_message: str) -> str:
    """
    Basic rule-based reply logic.
    - Uses session.mode (CBT / normal)
    - Uses temp_memory (mood, topic, name, etc. if present)
    - Detects a few simple patterns (greeting, thanks, exams, etc.)
    """

    text = user_message.lower()

    # ---- Crisis detection (very simple keywords) ----
    crisis_keywords = ["suicide", "kill myself", "end my life", "self harm", "die", "dying"]
    if any(word in text for word in crisis_keywords):
        return (
            "I'm really glad you told me that. 💛 Your safety is the most important thing.\n\n"
            "I’m only an AI and not a real human therapist, so I might not be enough in a crisis.\n"
            "Please reach out to someone you trust or a local mental health helpline immediately.\n\n"
            "If you're in immediate danger, please contact your local emergency number right now.\n"
            "You deserve support and you don’t have to go through this alone. 🌼"
        )

    # ---- Get some memory values if present ----
    name = session.temp_memory.get("name")
    mood = session.temp_memory.get("mood")
    topic = session.temp_memory.get("topic")

    # Small helper to personalize replies
    def maybe_name(prefix: str) -> str:
        if name:
            return f"{prefix}, {name}"
        return prefix

    # ---- Simple greeting detection ----
    if any(word in text for word in ["hi", "hello", "hey", "hii", "hola"]):
        if session.mode == Mode.CBT:
            return maybe_name("Hey") + " 🌱 I'm your CBT companion. " \
                "What’s the main thought or situation that’s been bothering you lately?"
        else:
            return maybe_name("Hey") + " 😊 I'm here to listen. How are you feeling today, really?"

    # ---- Simple 'thank you' detection ----
    if "thank" in text:
        return "You're welcome 💛 I'm glad I could be here for you. What's on your mind now?"

    # ---- Exams / study related ----
    if "exam" in text or "study" in text or "college" in text or "marks" in text:
        if session.mode == Mode.CBT:
            return (
                "Exams can put a lot of pressure on you, it's completely understandable to feel this way. 📚\n\n"
                "Can you tell me:\n"
                "1) What exactly are you thinking will happen? (worst case)\n"
                "2) On a scale of 0–10, how strong is that fear?\n\n"
                "We can then check how realistic that thought is together."
            )
        else:
            return (
                "Sounds like academics are stressing you out. 😥\n\n"
                "Tell me more about it—are you worried about marks, expectations, or something else?"
            )

    # ---- Mood-aware responses (if mood is stored in temp_memory) ----
    if mood == "anxious":
        if session.mode == Mode.CBT:
            return (
                "You mentioned feeling anxious earlier. 🌧️\n\n"
                "Right now, can you notice what thoughts are running in your mind?\n"
                "Try to write one main thought, and we’ll see how we can challenge it together."
            )
        else:
            return (
                "Anxiety can feel really heavy. 😔\n\n"
                "Let’s try something small together: take a slow breath in for 4 seconds, hold for 4, "
                "and breathe out for 6. Do this 3 times, then tell me how you feel."
            )

    # ---- Default: generic CBT vs normal ----
    if session.mode == Mode.CBT:
        return (
            "I hear you. 🌱 Let's work through this step by step.\n\n"
            "1) What happened? (the situation)\n"
            "2) What thought came to your mind? (the automatic thought)\n"
            "3) How did that make you feel? (emotion, 0–10 intensity)\n\n"
            "You can answer in your own words, no need to be perfect."
        )
    else:
        return (
            "I’m listening. 💬 You can tell me whatever you’re comfortable sharing.\n\n"
            "What happened, and how is it affecting you emotionally right now?"
        )


# =========================
# Routes
# =========================

@app.post("/chat", response_model=ChatResponse)
def chat(request: ChatRequest):
    """
    Main chat endpoint:
    - Ensures a session exists (creates one if missing)
    - Optionally updates mode
    - Records user message
    - Generates bot reply (using your logic)
    - Records bot reply
    - Returns full session snapshot (history, mode, temp memory)
    """
    # 1) Get or create session
    if request.session_id:
        session = session_store.get_session(request.session_id)
    else:
        session = session_store.create_session()

    # 2) If frontend sends mode, update it
    if request.mode is not None:
        session_store.set_mode(session.session_id, request.mode)
        session = session_store.get_session(session.session_id)

    # 3) Optional: update temp memory from metadata (e.g. mood, topic)
    if request.metadata:
        session_store.update_temp_memory(session.session_id, request.metadata)
        session = session_store.get_session(session.session_id)

    # 4) Save user message
    session_store.add_message(session.session_id, MessageRole.USER, request.message)
    session = session_store.get_session(session.session_id)

    # 5) Generate bot reply
    bot_reply = generate_bot_reply(session, request.message)

    # 6) Save bot reply
    session_store.add_message(session.session_id, MessageRole.BOT, bot_reply)
    session = session_store.get_session(session.session_id)

    # 7) Return everything
    return ChatResponse(
        session_id=session.session_id,
        reply=bot_reply,
        mode=session.mode,
        history=session.history,
        temp_memory=session.temp_memory,
    )


@app.post("/mode", response_model=SessionState)
def update_mode(req: ModeUpdateRequest):
    """Explicit endpoint to change mode: CBT / normal."""
    return session_store.set_mode(req.session_id, req.mode)


@app.post("/temp-memory", response_model=SessionState)
def update_temp_memory(req: TempMemoryUpdateRequest):
    """Set/update temporary memory (mood, topic, name, etc.)."""
    return session_store.update_temp_memory(req.session_id, req.data)


@app.get("/session/{session_id}", response_model=SessionState)
def get_session(session_id: str):
    """Get full session state (debug / dev)."""
    return session_store.get_session(session_id)


@app.get("/sessions", response_model=List[SessionState])
def list_sessions():
    """List all active sessions (debug)."""
    return session_store.list_sessions()


# For `python main.py` dev run (optional)
if __name__ == "__main__":
    import uvicorn
    uvicorn.run("main:app", host="0.0.0.0", port=8000, reload=True)
