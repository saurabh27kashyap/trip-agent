"""Chat with the agent in the terminal and watch each step.

    python chat.py
"""

import logging

from app.config import get_settings
from app.guardrails import Rejected
from app.llm import LLM, LLMError
from app.session import new_agent

logging.basicConfig(level=logging.INFO, format="   %(message)s")
for noisy in ("httpx", "httpcore", "groq"):
    logging.getLogger(noisy).setLevel(logging.WARNING)

if __name__ == "__main__":
    settings = get_settings()
    agent = new_agent(settings, LLM(settings))
    print("Trip planner agent. Type 'quit' to exit.\n")
    while (text := input("you > ").strip()).lower() not in ("quit", "exit"):
        try:
            print(f"\nagent > {agent.reply(text)}\n")
        except Rejected as err:
            print(f"\nagent > {err.message}\n")
        except LLMError:
            print("\nagent > The language model is unavailable right now. Try again shortly.\n")
