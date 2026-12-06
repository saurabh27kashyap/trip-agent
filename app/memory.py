"""Memory.

Short-term: the messages of the current conversation, so "make it 2 more days"
            still knows the trip is to Manali. Old turns are dropped to save tokens.
Long-term:  facts about the user ("feels cold easily"), saved to a JSON file
            so they are still there next time.
"""

import json
from pathlib import Path


class Conversation:
    """Short-term memory for one chat session."""

    def __init__(self, max_turns: int) -> None:
        self.max_turns = max_turns
        self.messages: list[dict] = []

    def add(self, message: dict) -> None:
        self.messages.append(message)

    def last_assistant(self) -> str:
        """The assistant's last text reply (the scope check needs it for 'yes'/'that one')."""
        for m in reversed(self.messages):
            if m["role"] == "assistant" and m.get("content"):
                return m["content"]
        return ""

    def recent(self) -> list[dict]:
        """The last `max_turns` user turns, with everything that followed each one.

        Cutting only at a user message keeps each tool call together with its
        result. The API rejects a tool result whose call was cut off.
        """
        user_turns = [i for i, m in enumerate(self.messages) if m["role"] == "user"]
        if len(user_turns) <= self.max_turns:
            return self.messages
        return self.messages[user_turns[-self.max_turns]:]


class Preferences:
    """Long-term memory: short notes about the user, kept in a JSON file."""

    MAX_NOTES = 20

    def __init__(self, path: Path) -> None:
        self.path = path
        self.notes: list[str] = json.loads(path.read_text("utf-8")) if path.exists() else []

    def add(self, note: str) -> str:
        note = " ".join(note.split())[:200]
        if not note:
            return "Error: empty note."
        if note.lower() in (n.lower() for n in self.notes):
            return "Already remembered."
        self.notes = (self.notes + [note])[-self.MAX_NOTES:]
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.path.write_text(json.dumps(self.notes, indent=2, ensure_ascii=False), "utf-8")
        return f"Remembered: {note}"

    def as_text(self) -> str:
        return "\n".join(f"- {n}" for n in self.notes) or "- nothing yet"
