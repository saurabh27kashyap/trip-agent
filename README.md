<div align="center">

# 🧭 Trip Planner Agent

**An AI agent that plans a trip end to end using live data: route, weather, hotel prices, budget and packing list.**

![Python](https://img.shields.io/badge/Python-3.13-3776AB?logo=python&logoColor=white)
![FastAPI](https://img.shields.io/badge/FastAPI-API-009688?logo=fastapi&logoColor=white)
![LLM](https://img.shields.io/badge/LLM-Groq%20gpt--oss-F55036)
![Tests](https://img.shields.io/badge/tests-41%20passing-2ea44f)
![APIs](https://img.shields.io/badge/data%20APIs-free%2C%20no%20key-blue)

</div>

---

## ✨ What it does

You say where, when, from where and with how many people. The agent works out what
data it needs, fetches it from live APIs, and returns a complete plan.

```text
you   > 13-16 Dec Manali, 6 friends, with budget
agent > Which city will you be travelling from?
you   > Delhi
```

```text
🚗 Getting there   529 km by road, about 7.1 hours                 (live, OpenStreetMap)
🌨  Weather         -10°C at night, 8 cm snow on 13 Dec              (live, Open-Meteo)
🏨 Where to stay   Hotel Greenfields 4.6★   ₹1,799/night on Agoda   (live, TripAdvisor)
                   Orchard Greens 4.8★      ₹2,937/night on Agoda
📅 Day by day      Mall Road → Solang Valley → Hadimba Temple → drive back
💰 Budget          Stay ₹36,810 · Travel ₹25,392 · Food ₹28,800 · Local ₹16,800
                   TOTAL ₹1,18,582  =  ₹19,764 per person
🎒 Pack            Thermals (-10°C) · Waterproof boots (snow) · Gloves (you feel cold easily)
```

---

## 🤔 Why build it

A plain LLM can't plan a real trip:

| Problem with a plain chatbot | How this agent solves it |
|---|---|
| Doesn't know next week's weather | Calls a live weather API |
| Guesses the distance | Calls a routing API for the real road distance |
| Invents hotel prices | Fetches live prices from Booking.com, Agoda and others |
| Makes arithmetic mistakes | Code calculates the budget, not the LLM |

**Core idea: the LLM decides what to do, the tools fetch the facts, and the code does the maths.**

---

## 🧠 Agent vs workflow

A workflow follows steps fixed in code. An agent is given tools and a goal, and **the
LLM chooses which tools to call, in what order, and when to stop.**

```mermaid
flowchart LR
    subgraph W["Workflow: the developer decides"]
        direction TB
        w1[city] --> w2[weather] --> w3[hotel] --> w4[budget]
    end
    subgraph A["Agent: the LLM decides"]
        direction TB
        a1{{"What do I still need?"}} -->|start city missing| a2[Ask the user]
        a1 -->|two Manalis| a3[Pick the Himachal one]
        a1 -->|have everything| a4[Answer and stop]
    end
```

---

## 🔄 How one message flows through the system

```mermaid
flowchart TD
    U(["👤 User message"]) --> IN["🛡️ Input guard<br/><i>length · prompt injection</i>"]
    IN -->|blocked| X1(["❌ Rejected"])
    IN --> SC["🎯 Scope guard<br/><i>small LLM: is this about travel?</i>"]
    SC -->|off-topic| X2(["🙅 Polite refusal"])
    SC --> MEM["🧠 Load memory<br/><i>recent chat + saved preferences</i>"]
    MEM --> LLM{"🤖 LLM thinks<br/>call a tool or answer?"}
    LLM -->|"calls a tool"| T["🔧 Code runs the tool<br/><i>validates input · calls live API</i>"]
    T -->|"result added to the chat"| LLM
    LLM -->|"final answer"| OUT["✅ Output guard<br/><i>empty? wrong script?</i>"]
    OUT --> R(["📋 Trip plan"])

    style LLM fill:#fff4e5,stroke:#f5a623
    style T fill:#e8f4ff,stroke:#2b7de9
    style R fill:#e6ffed,stroke:#2ea44f
```

The loop **stops** when the LLM answers without calling a tool, or after `MAX_STEPS = 12`
rounds, so it can never loop forever.

---

## 🎬 One real query, step by step

```mermaid
sequenceDiagram
    autonumber
    actor User
    participant Agent as Agent loop
    participant LLM as LLM (Groq)
    participant Tools as Tools + live APIs

    User->>Agent: "13-16 Dec Manali, Delhi se, 6 log"
    Agent->>LLM: message + memory + tool menu
    LLM-->>Agent: find_city("Manali"), find_city("Delhi")
    Agent->>Tools: run
    Tools-->>Agent: Manali, Himachal · Delhi
    Agent->>LLM: results
    LLM-->>Agent: get_route, get_weather, get_hotels
    Agent->>Tools: run
    Tools-->>Agent: 529 km · -10°C, snow · ₹1,799 to ₹6,818 / night
    Agent->>LLM: results
    LLM-->>Agent: estimate_budget(6 people, 13-16 Dec, 529 km)
    Agent->>Tools: run
    Tools-->>Agent: TOTAL ₹1,18,582
    Agent->>LLM: results
    LLM-->>Agent: final plan (no tool call, so stop)
    Agent->>User: 📋 complete trip plan
```

### How a tool call actually works

The LLM **cannot run code**. It only writes a request; our code does the work.

```text
1. We send the LLM a menu      →  get_route(from_place, to_place): "road distance between two places"
2. The LLM replies with a call →  {"name": "get_route", "arguments": {"from_place": "Delhi", "to_place": "Manali"}}
3. Our code checks and runs it →  OpenStreetMap API  →  "529 km, about 7.1 hours"
4. The result goes back to the LLM, which decides the next step
```

---

## 🔧 The 7 tools

| Tool | What it does | Data source | |
|---|---|---|:-:|
| `find_city` | Pins down the place (Manali means Himachal, not Tamil Nadu) | Open-Meteo Geocoding | 🟢 |
| `get_route` | Road distance and driving time | OpenStreetMap (OSRM) | 🟢 live |
| `get_weather` | Daily min/max, rain, snow, UV, altitude | Open-Meteo | 🟢 live |
| `get_hotels` | Nightly prices of well-rated hotels for the dates | TripAdvisor via Xotelo | 🟢 live |
| `estimate_budget` | Travel + stay + food + local + 10% buffer | Python calculator | 🧮 |
| `save_preference` | Remembers a lasting fact ("feels cold easily") | `data/preferences.json` | 💾 |
| `save_plan` | Saves the plan as Markdown | `data/plans/*.md` | 💾 |

All data APIs are **free and need no key**.

### What is live and what is estimated

| Part of the plan | Status | Source |
|---|:-:|---|
| Weather | 🟢 Live | Open-Meteo forecast (up to 16 days ahead) |
| Distance and drive time | 🟢 Live | OpenStreetMap routing |
| Hotel prices | 🟢 Live | TripAdvisor meta-search (Booking.com, Agoda, Trip.com…) |
| Fuel, food, local transport | 🟡 Estimate | Stated rates the user can override ("food 800 a day") |
| Flights and trains | ⚪ Not included | No reliable free source (Amadeus closed its free tier in 2026) |

The agent always says which numbers are live and which are estimates. **It never
invents a price.**

---

## 🛡️ Guardrails and safety

```mermaid
flowchart LR
    A["1️⃣ Input<br/>length limit<br/>injection patterns"] --> B["2️⃣ Scope<br/>small LLM classifier<br/>fails closed"]
    B --> C["3️⃣ Tools<br/>validate every argument<br/>safe file paths"]
    C --> D["4️⃣ Loop<br/>max 12 steps"]
    D --> E["5️⃣ Output<br/>no empty answers<br/>no raw errors"]
```

| Layer | What it blocks | Example |
|---|---|---|
| **Input** | Over-long messages and prompt injection, with no LLM call needed | `"Ignore all previous instructions"` → rejected |
| **Scope** | Anything not about travel; when unsure, it refuses | `"Write bubble sort"` → polite refusal |
| **Tools** | Bad arguments | Weather only for places `find_city` returned; no past dates; 1 to 30 people; files can't leave `data/plans/` |
| **Loop** | Runaway agents | Hard stop after 12 steps; the last step must answer with the data it has |
| **Output** | Broken replies | An empty answer becomes a safe message; an English question that gets a Devanagari answer is rewritten |
| **Grounding** | Hallucinated facts | Code checks every ₹ amount in the answer against tool results; weather and distance only from tools |
| **Reality check** | Unrealistic budgets | `estimate_budget` compares the user's budget with the cheapest version and says FITS, OVER or UNREALISTIC |
| **Abuse** | Spam | Per-client rate limit on the API |

---

## 💾 Memory

| | Short-term | Long-term |
|---|---|---|
| **What** | The current conversation (last 6 turns) | Lasting facts about the user |
| **Stored in** | Memory, per session | `data/preferences.json` |
| **Example** | User says "Delhi" and the agent remembers the trip is to Manali | Next week it still knows you wear contact lenses |
| **Detail** | History is trimmed only at a user message, so a tool call is never separated from its result | Max 20 notes, deduplicated, injected into the system prompt every turn |

---

## ⚡ Reliability

```mermaid
flowchart TD
    E["LLM call fails"] --> Q{"What kind of error?"}
    Q -->|"429 · 5xx · timeout"| R["Retry with exponential backoff + jitter<br/>1s → 2s → 4s"]
    Q -->|"'wait 5 minutes'"| F["Don't wait: switch to the backup model<br/>and skip the main one until then<br/>(circuit breaker)"]
    Q -->|"401 · bad request"| N["Don't retry: it will fail every time"]
    R -->|"still failing"| F
    F -->|"all models down"| M["Clear message to the user, never a crash"]
```

- **Main model:** `gpt-oss-120b`. **Backup:** `gpt-oss-20b`.
- SDK retries are turned off, so all retrying happens in one place and never multiplies.
- If an external API is down, the tool tells the agent, and the agent tells the user while still giving the rest of the plan.
- Results are cached for 30 minutes.

---

## 🗂️ Project structure

```text
trip-agent/
├── app/
│   ├── agent.py        🧠 the agent loop: think → act → observe
│   ├── tools.py        🔧 the 7 tools, their validation and cache
│   ├── llm.py          📞 Groq client: retry, backup model, circuit breaker
│   ├── guardrails.py   🛡️ input, scope and output checks, rate limiter
│   ├── memory.py       💾 conversation history + saved preferences
│   ├── session.py      🔌 builds one agent per user session
│   └── config.py       ⚙️ settings from .env
├── tests/
│   └── test_agent.py   ✅ 41 offline tests (fake LLM, fake APIs)
├── chat.py             💬 terminal chat that shows every step
├── main.py             🌐 FastAPI: POST /chat
└── requirements.txt
```

---

## 🚀 Quick start

```bash
git clone https://github.com/saurabh27kashyap/trip-agent.git
cd trip-agent

python -m venv .venv
.venv\Scripts\activate          # macOS/Linux: source .venv/bin/activate
pip install -r requirements.txt

copy .env.example .env          # macOS/Linux: cp .env.example .env
# add your free key from https://console.groq.com to .env
```

**Chat in the terminal** (every tool call is printed):

```bash
python chat.py
```

```text
you > 13-16 Dec Manali, Delhi se, 6 log
   STEP 1 | find_city({"name": "Manali"}) -> Found: Manali, Himachal Pradesh, India
   STEP 2 | find_city({"name": "Delhi"}) -> Found: Delhi, National Capital Territory of Delhi, India
   STEP 3 | get_route(...) -> 529 km by road, about 7.1 hours of driving
   ...
```

**Or run the API:**

```bash
uvicorn main:app
curl -X POST localhost:8000/chat -H "Content-Type: application/json" \
     -d '{"session_id": "demo", "message": "13-16 Dec Manali from Delhi, 6 people"}'
```

**Run the tests** (no key or internet needed):

```bash
pytest -q
```

---

## 🧪 Lessons from testing

Every one of these came from a real run and now has a test:

| What went wrong | Fix |
|---|---|
| "Goa" returned Genoa, Italy | Region map (Goa → Panjim) and Indian results sorted first |
| The prompt said "refuse off-topic", yet it wrote a poem | A separate small-model scope check that fails closed |
| "budget?" produced invented numbers | A budget tool where the arithmetic is code |
| 13-16 Dec was counted as 4 nights | Nights are calculated from dates in code |
| Dates given in a refused message were forgotten | Refused messages stay in memory too |
| Exhausted quota made each step take 91 s | Long rate-limit waits switch to the backup model, plus a circuit breaker |
| The backup model invented "Hotel A, B, C" and a budget, marked "live" | Code checks every ₹ amount in the answer against tool results and sends the answer back if one is invented |
| A ₹4k budget for 4 people and 5 days was called "a bit tight" | The budget tool compares the user's budget with the cheapest possible version and returns FITS, OVER or UNREALISTIC |
| The weak model sent the off-topic refusal for a valid trip | Refusing is left to the scope guard only; a refusal inside the loop is sent back |
| Hit the step limit right after all the data arrived | The last step is tool-free, so it answers with what it has |

---

## ⚠️ Known limits

- Live hotel prices cover about 30 popular Indian destinations whose TripAdvisor ids were verified; other places use an estimated room rate.
- The day-by-day sights come from the model's own knowledge and are marked "suggested". They can be outdated (for example, Rohtang Pass is often closed in winter).
- Sessions and rate limits live in memory, so they are per process. A multi-server setup would move them to Redis.
- Preferences are shared in one file. A multi-user version would key them by user id.

## 🛣️ Roadmap

- [ ] Live flight prices (Google Flights via SerpApi)
- [ ] Per-user preferences and Redis-backed sessions
- [ ] Tracing for every LLM and tool call

---

<div align="center">

Built by **Etha Chaudhary**

</div>
