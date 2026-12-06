"""The agent loop.

    repeat (at most max_steps times):
        THINK    the model reads the conversation and decides:
                 call a tool, or give the final answer
        ACT      our code runs the tool it asked for
        OBSERVE  the result is added to the conversation
    stop when the model answers without asking for a tool
"""

import json
import logging
import time
from datetime import date, timedelta

from app.guardrails import FALLBACK, REFUSAL, check_input, check_output, in_scope, wrong_script
from app.llm import LLM
from app.memory import Conversation
from app.tools import TOOL_SCHEMAS, Tools, short_args

log = logging.getLogger(__name__)

SYSTEM_PROMPT = """You are a trip planning assistant for travellers in India. You plan a trip
end to end: how to get there, the weather, a day-by-day plan, the budget, and what to pack.
Today is {today}. Tomorrow ("kal") is {tomorrow}; the day after ("parso") is {day_after}.

Before planning you need: destination, starting city, dates (or number of nights) and
number of people. READ THE WHOLE CONVERSATION FIRST: the user may have given these earlier.
Ask only for what is still missing, in one short question. If details conflict
(for example "13-16 Dec" but "for 1 week"), ask which one is right.
As soon as you have all four, START CALLING TOOLS in that same turn. Do not ask about
optional things (budget style, special rates, diet): use the defaults and say so.

How to work:
1. find_city for the destination and for the starting city. Use labels exactly as returned.
2. In ONE turn call: get_route (start -> destination), get_weather for the trip dates
   (at most 7 days), and get_hotels for the destination (check_in = first day,
   check_out = last day).
3. estimate_budget with the trip's first and last day and the one-way km from get_route. travel_mode: car if the road
   distance is under about 700 km, otherwise train or flight. style "mid" unless the user
   says otherwise. Pass any price the user gives you as overrides.
4. Answer with these sections, as short bullet points:
   Trip summary | Getting there | Weather | Where to stay | Day-by-day plan | Budget | What to pack
   - Getting there: the km and hours from get_route.
   - Day-by-day plan: well-known sights from your own knowledge, marked "suggested".
   - Where to stay: 3 hotels from get_hotels with their live price and site.
   - Budget: copy the lines from estimate_budget. Say which parts are live and which are estimates.
   - What to pack: a reason from the weather for each item.
5. When the user states a new lasting fact (home city, diet, health, feels cold), call
   save_preference. Skip facts already listed below.
6. Call save_plan only when the user asks to save.

Rules:
- Every rupee figure must come from get_hotels or estimate_budget. Never make up prices.
  Hotel prices are live. Flight and train prices are not available: say so if asked.
- Weather and distances come only from tools. If a tool fails, say so.
- A trip more than 16 days away has no forecast yet: give general advice for that month, labelled.
- If the message has nothing to do with travel, reply exactly: "{refusal}"
- Reply in the user's language and script (Hinglish in English letters if they write that).

What you know about this user:
{preferences}"""


class TripAgent:
    def __init__(self, llm: LLM, tools: Tools, conversation: Conversation, max_steps: int) -> None:
        self.llm, self.tools, self.conversation, self.max_steps = llm, tools, conversation, max_steps

    def reply(self, user_message: str) -> str:
        """Answer one user message. Raises Rejected for bad input."""
        # GUARDRAILS first: free checks, then the scope check.
        text = check_input(user_message)
        self.conversation.add({"role": "user", "content": text})
        if not in_scope(self.llm, self.conversation.last_assistant(), text):
            log.info("SCOPE | refused: %r", text[:60])
            # Kept in memory too, so the conversation still makes sense afterwards.
            self.conversation.add({"role": "assistant", "content": REFUSAL})
            return REFUSAL

        for step in range(1, self.max_steps + 1):
            # 1. THINK - system prompt (rebuilt each time, so new preferences show up)
            #    plus the recent conversation (short-term memory).
            today = date.today()
            system = SYSTEM_PROMPT.format(
                today=today.strftime("%A %Y-%m-%d"),
                tomorrow=(today + timedelta(days=1)).isoformat(),
                day_after=(today + timedelta(days=2)).isoformat(),
                refusal=REFUSAL, preferences=self.tools.preferences.as_text())
            messages = [{"role": "system", "content": system}] + self.conversation.recent()
            started = time.monotonic()
            msg = self.llm.chat(messages, tools=TOOL_SCHEMAS)
            log.info("STEP %d | model replied in %.1fs", step, time.monotonic() - started)

            # No tool asked for: this is the final answer. Stop.
            if not msg.tool_calls:
                answer = check_output(msg.content)
                if wrong_script(text, answer):  # OUTPUT GUARDRAIL: one rewrite
                    log.info("OUTPUT | answer was in Devanagari, asking for English letters")
                    fixed = self.llm.chat(messages + [
                        {"role": "assistant", "content": answer},
                        {"role": "user", "content": "Rewrite that answer in English letters "
                                                    "(Roman script). Same content, no Devanagari."}],
                        tools=TOOL_SCHEMAS)
                    if fixed.content and not wrong_script(text, fixed.content):
                        answer = check_output(fixed.content)
                self.conversation.add({"role": "assistant", "content": answer})
                return answer

            # 2. ACT + 3. OBSERVE
            self.conversation.add({"role": "assistant", "content": msg.content or "", "tool_calls": [
                {"id": c.id, "type": "function",
                 "function": {"name": c.function.name, "arguments": c.function.arguments}}
                for c in msg.tool_calls]})
            for call in msg.tool_calls:
                args = _parse(call.function.arguments)
                result = self.tools.run(call.function.name, args)
                log.info("STEP %d | %s(%s) -> %s", step, call.function.name, short_args(args),
                         result.splitlines()[0][:90])
                self.conversation.add({"role": "tool", "tool_call_id": call.id, "content": result})

        log.warning("Hit max_steps (%d) without a final answer", self.max_steps)
        self.conversation.add({"role": "assistant", "content": FALLBACK})
        return FALLBACK


def _parse(raw: str | None) -> dict:
    try:
        args = json.loads(raw or "{}")
        return args if isinstance(args, dict) else {}
    except json.JSONDecodeError:
        return {}
