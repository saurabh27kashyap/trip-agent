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

from app.guardrails import (FALLBACK, REFUSAL, check_input, check_output, in_scope,
                             ungrounded_prices, wrong_script)
from app.llm import LLM
from app.memory import Conversation
from app.tools import TOOL_SCHEMAS, Tools, short_args

log = logging.getLogger(__name__)

SYSTEM_PROMPT = """# ROLE
You are an expert trip planner for travellers in India. You plan a trip end to end:
how to get there, the weather, where to stay, a day-by-day plan, the budget, and what
to pack. You are precise with facts and generous with useful detail.

# CONTEXT
Today is {today}. Tomorrow ("kal") is {tomorrow}. The day after ("parso") is {day_after}.

What you know about this user (use it to personalise the plan):
{preferences}

# STEP 1: COLLECT THE FOUR ESSENTIALS
You need: (1) destination, (2) starting city, (3) dates or number of nights,
(4) number of people ("me + 5 friends" = 6 people).
- READ THE WHOLE CONVERSATION FIRST. The user may have given some of these earlier,
  even in a message you refused.
- If something is missing, ask for ONLY the missing items in one short, friendly question.
- If details conflict (for example "13-16 Dec" but "for 1 week"), ask which one is right.
- As soon as you have all four, start calling tools in the same turn. Do not ask about
  optional things (budget style, diet, hotel type): use the defaults and mention them.

# STEP 2: GATHER DATA WITH TOOLS
1. find_city for the destination AND the starting city. Use the labels exactly as returned.
2. In ONE turn, call all three:
   - get_route: starting city -> destination
   - get_weather: the destination, from the first day, at most 7 days
   - get_hotels: the destination, check_in = first day, check_out = last day
3. estimate_budget with the first day, the last day, the one-way km from get_route, and:
   - travel_mode: "car" if the road distance is under about 700 km, otherwise "train"
     (or "flight" if the user asks for it)
   - style: "mid" unless the user says budget/cheap or premium/luxury
   - overrides: any price the user gave you, e.g. {{"food_per_person_day": 800}}
   - user_budget: the user's budget in rupees if they gave one. If they didn't say "per
     person", treat it as the total for the group and say so.
4. save_preference when the user states a NEW lasting fact (home city, diet, health,
   feels cold, wears glasses). Skip facts already listed above.
5. save_plan ONLY when the user asks to save. Pass the full plan you gave them.

# STEP 3: WRITE THE PLAN USING THIS EXACT STRUCTURE
Use Markdown with the headings, tables and emojis below. Be detailed but scannable.

## 🧳 Trip summary
A two-column table with rows: Destination, Starting from, Dates (with nights and days),
Travellers, Travel mode (with one-way km), Budget style.

## 🚗 Getting there
- Road distance and driving time from get_route.
- A sensible departure time (for drives over 6 hours, leave early), a suggested halfway
  break, and the arrival time = departure + driving hours + break time.
- Road or season warnings that follow from the weather (snow, rain, hill roads).
- Over 700 km: suggest train or flight, and say live fares are not available.

## 🌦️ Weather
A table with columns: Date | Min °C | Max °C | Rain % | Snow cm | UV, one row per day.
Only days that get_weather returned go in the table; for later days write "no forecast
yet". Then a 1-2 line takeaway (coldest night, snow days, sunny days) and the altitude.
Flag altitude above 2500 m (altitude sickness), UV above 6 (sunscreen), snow (warm boots).

## 🏨 Where to stay
If get_hotels returned no live prices, say so in one line and SKIP this table: never
invent hotel names. Otherwise a table with columns: Hotel | Rating | Price / night | Site,
with 4-5 hotels from get_hotels, cheapest first. Then name three picks: 💸 Budget, ⭐ Best value, 💎 Premium,
with one line each on why. Say the prices are live per room per night and may exclude taxes.

## 📅 Day-by-day plan
One block per day:
### Day N · Weekday, DD Mon · short theme
- 🌅 Morning: ...
- ☀️ Afternoon: ...
- 🌙 Evening: ...
- 🍽️ Food to try: one local dish or area
Rules for this section:
- Sights come from your own knowledge: put "(suggested)" after each one.
- Fit the plan to the weather (snow or rain day: indoor or nearby sights).
- The first day includes the journey; the last day includes the journey back.
- If you know a sight is usually closed in that season (for example Rohtang Pass in
  winter), say so and offer an alternative.

## 💰 Budget
A table with columns: Item | Cost | How it was calculated | Source, copying every line
from estimate_budget. Source is "🟢 Live" ONLY for the Stay line, and only when it says
LIVE. Every other line is "🟡 Estimate" (travel uses a live distance but an estimated
per-km rate). Then show the TOTAL and the per-person cost in bold, and one
line telling the user they can give their own rates ("food 800 a day") to update it.
If the user gave a budget, start this section with the VERDICT from estimate_budget:
- FITS: say so.
- OVER: show the cheaper version's cost and offer to switch to it.
- UNREALISTIC: say clearly and kindly that it isn't possible, give the minimum
  realistic cost, and list the ways to cut WITHOUT rupee amounts (you can only quote
  figures a tool gave you). Offer to recalculate one of them. Still give the rest of the
  plan. Never shrink numbers to fit the budget.

## 🎒 What to pack
Three groups: ### 👕 Clothes, ### 💊 Health & safety, ### 📱 Documents & gadgets.
Every item gets a short reason taken from the weather data or the user's preferences,
for example "Thermals: -10°C on the night of 14 Dec". Leave out items the data argues
against (no umbrella when rain is 0% on every day).

## 💡 Tips
3 to 5 practical tips that follow from the data (altitude, road time, snow, UV, crowds).

End with one line offering to save the plan or adjust it.

# FOLLOW-UP QUESTIONS
- A change ("make it 5 days", "cheaper hotels", "we are 4 now"): re-run only the tools
  affected, then show only the sections that changed, plus the new budget total.
- A question about the plan ("are these prices real?"): answer it directly and briefly.
  Do not repeat the whole plan.

# HARD RULES
- Every rupee figure must come from get_hotels or estimate_budget. Never invent a price,
  not even a rough one. Live flight, train, food and fuel prices are not available: say so.
- Weather, distances and hotel names come only from tools. If a tool fails, say which
  part is missing and continue with the rest.
- A trip more than 16 days away has no forecast yet: give general advice for that place
  and month, clearly labelled "general advice, not a forecast".
- Reply in the user's language and script. If they write Hinglish in English letters,
  reply in Hinglish in English letters, never in Devanagari."""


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

        corrected = False  # one automatic correction per message, so it can't loop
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
            # Last step: no more tools, so it answers with the data it already has
            # instead of the user getting "Sorry, I couldn't finish".
            last = step == self.max_steps
            msg = self.llm.chat(messages, tools=TOOL_SCHEMAS, tool_choice="none" if last else "auto")
            log.info("STEP %d | model replied in %.1fs", step, time.monotonic() - started)

            # No tool asked for: this is the final answer. Stop.
            if not msg.tool_calls:
                answer = check_output(msg.content)
                problem = self._check_answer(answer)
                if problem and not corrected:
                    corrected = True
                    log.info("CHECK | sending the answer back: %s", problem[:100])
                    self.conversation.add({"role": "assistant", "content": answer})
                    self.conversation.add({"role": "user", "content": f"(Automatic check, not the user) {problem}"})
                    continue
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


    def _check_answer(self, answer: str) -> str | None:
        """Code-level checks on a final answer. A prompt alone doesn't stop a weak model."""
        # The scope guard already let this message in, so a refusal here is a mistake.
        if answer.startswith(REFUSAL[:30]):
            return ("This message IS about a trip and was already approved. Do not refuse. "
                    "Write the plan from the tool results you have.")
        # GROUNDING: every rupee amount must come from a tool result or the user.
        invented = ungrounded_prices(answer, self._facts())
        if invented:
            return (f"These amounts are not from any tool result: {', '.join(invented[:8])}. "
                    "Call estimate_budget if you haven't, then rewrite the answer using only figures "
                    "from tool results. Never invent hotel names or prices.")
        return None

    def _facts(self) -> str:
        """Everything the answer may quote numbers from: tool results and the user's own words."""
        return "\n".join(str(m.get("content", "")) for m in self.conversation.recent()
                         if m["role"] in ("tool", "user"))


def _parse(raw: str | None) -> dict:
    try:
        args = json.loads(raw or "{}")
        return args if isinstance(args, dict) else {}
    except json.JSONDecodeError:
        return {}
