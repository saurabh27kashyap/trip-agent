"""Builds one agent per chat session. The API and the terminal chat both use this."""

from pathlib import Path

from app.agent import TripAgent
from app.config import Settings
from app.llm import LLM
from app.memory import Conversation, Preferences
from app.tools import Tools


def new_agent(settings: Settings, llm: LLM) -> TripAgent:
    data = Path(settings.data_dir)
    tools = Tools(Preferences(data / "preferences.json"), data / "plans")
    return TripAgent(llm, tools, Conversation(settings.history_turns), settings.max_steps)
