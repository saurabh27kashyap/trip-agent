"""The agent's six tools.

  find_city        confirm which place the user means            (Open-Meteo geocoding)
  get_weather      daily forecast + UV + altitude                (Open-Meteo, live)
  get_route        road distance and driving time A -> B         (OpenStreetMap OSRM, live)
  get_hotels       real hotel prices for the dates                (TripAdvisor via Xotelo, live)
  estimate_budget  trip cost: live hotel prices + real distance   (calculator, no LLM maths)
  save_preference  remember something about the user
  save_plan        write the finished plan to a file

All data sources are free and need no API key. The model only asks for a tool by
name; this code checks the arguments and runs it.
"""

import difflib
import json
import logging
import math
import re
import statistics
import time
from concurrent.futures import ThreadPoolExecutor
from datetime import date, timedelta
from pathlib import Path

import httpx

from app.memory import Preferences

log = logging.getLogger(__name__)

FORECAST_DAYS = 16  # Open-Meteo forecasts at most 16 days ahead
CACHE_SECONDS = 30 * 60

# Tourist towns that share a name with a bigger town elsewhere: which state is meant.
FAMOUS = {"manali": "Himachal Pradesh", "ooty": "Tamil Nadu", "munnar": "Kerala",
          "mussoorie": "Uttarakhand", "rishikesh": "Uttarakhand", "kasol": "Himachal Pradesh"}

# Popular destinations that are states or regions, mapped to their main town.
REGIONS = {
    "goa": "Panjim", "north goa": "Panjim", "south goa": "Madgaon", "kerala": "Kochi",
    "ladakh": "Leh", "kashmir": "Srinagar", "andaman": "Port Blair", "coorg": "Madikeri",
    "spiti": "Kaza", "sikkim": "Gangtok",
}

# TripAdvisor location ids for Xotelo. Each one was checked against the live API
# (2026-12-06). There is no free name -> id search, so unknown places get no live prices.
TRIPADVISOR_IDS = {
    "manali": "g297618", "goa": "g297604", "panjim": "g297604", "madgaon": "g297604",
    "shimla": "g304552", "jaipur": "g304555", "udaipur": "g297672", "rishikesh": "g580106",
    "leh": "g297625", "mumbai": "g304554", "delhi": "g304551", "new delhi": "g304551",
    "agra": "g297683", "darjeeling": "g304557", "munnar": "g303881", "kochi": "g297633",
    "varanasi": "g297685", "nainital": "g297686", "dehradun": "g297687",
    "pondicherry": "g659792", "puducherry": "g659792", "bengaluru": "g297628",
    "bangalore": "g297628", "gangtok": "g659796", "srinagar": "g297623", "amritsar": "g303884",
    "jaisalmer": "g297667", "madurai": "g297677", "chikmagalur": "g297629",
    "gulmarg": "g297619", "mahabalipuram": "g1162480", "shillong": "g503702",
    "hyderabad": "g297586", "chennai": "g304556", "kolkata": "g304558", "pune": "g297654",
}
XOTELO = "https://data.xotelo.com/api"

# Rough Indian prices in rupees. These are ASSUMPTIONS, not live prices, and the
# user can override any of them ("our hotel is 2000 a night").
RATES = {
    "hotel_per_room_night": {"budget": 1500, "mid": 3500, "premium": 8000},
    "food_per_person_day": {"budget": 600, "mid": 1200, "premium": 2500},
    "local_per_person_day": {"budget": 300, "mid": 700, "premium": 1500},  # cabs, entry fees
    "car_per_km": 12,               # per car: fuel ~8 + tolls ~2 + driver/wear ~2
    "bus_per_person_km": 2.5,       # AC sleeper / Volvo
    "train_per_person_km": 1.5,     # 3AC
    "flight_per_person_one_way": 6000,
}
PEOPLE_PER_CAR, PEOPLE_PER_ROOM, BUFFER = 4, 2, 0.10
OVERRIDABLE = {"hotel_per_room_night", "food_per_person_day", "local_per_person_day", "car_per_km",
               "bus_per_person_km", "train_per_person_km", "flight_per_person_one_way"}


# --- HTTP with retry ---------------------------------------------------------
def get_json(url: str, params: dict) -> dict:
    """GET a JSON API. Retries timeouts and 5xx errors once, never 4xx."""
    for attempt in range(2):
        try:
            resp = httpx.get(url, params=params, timeout=15,
                             headers={"User-Agent": "trip-planner-agent/1.0"})
            if resp.status_code < 500:
                resp.raise_for_status()
                return resp.json()
        except (httpx.TimeoutException, httpx.ConnectError):
            if attempt == 1:
                raise
        time.sleep(1)
    resp.raise_for_status()
    return resp.json()


def inr(amount: float) -> str:
    """Indian rupee format: 110471 -> ₹1,10,471."""
    s = str(int(round(amount)))
    head, tail = s[:-3], s[-3:]
    groups = []
    while len(head) > 2:
        groups.insert(0, head[-2:])
        head = head[:-2]
    if head:
        groups.insert(0, head)
    return "₹" + ",".join(groups + [tail]) if groups else "₹" + tail


# --- Tool schemas shown to the model ----------------------------------------
def _schema(name: str, description: str, properties: dict, required: list[str]) -> dict:
    return {"type": "function", "function": {
        "name": name, "description": description,
        "parameters": {"type": "object", "properties": properties, "required": required},
    }}


PLACE = {"type": "string", "description": "Exact label returned by find_city"}
DAY = {"type": "string", "description": "YYYY-MM-DD"}

TOOL_SCHEMAS = [
    _schema("find_city", "Find a place by name. Call it for the destination and the starting city.",
            {"name": {"type": "string",
                      "description": "City, optionally with state: 'Manali' or 'Shimla, Himachal'"}},
            ["name"]),
    _schema("get_weather", "Daily forecast: min/max temperature, rain chance, snow, UV index, altitude.",
            {"place": PLACE, "start_date": {"type": "string", "description": "YYYY-MM-DD"},
             "days": {"type": "integer", "description": "1 to 7"}},
            ["place", "start_date", "days"]),
    _schema("get_route", "Road distance (km) and driving time between two places.",
            {"from_place": PLACE, "to_place": PLACE}, ["from_place", "to_place"]),
    _schema("get_hotels", "Live hotel prices per night for the destination and dates "
            "(Booking.com, Agoda and others, via TripAdvisor).",
            {"place": PLACE, "check_in": DAY, "check_out": DAY}, ["place", "check_in", "check_out"]),
    _schema("estimate_budget", "Calculate the trip cost. Use the one-way road distance from get_route. "
            "Call get_hotels first: the stay cost then uses those live prices automatically. "
            "Every rupee figure you tell the user must come from this tool.",
            {"people": {"type": "integer"},
             "start_date": {"type": "string", "description": "First day, YYYY-MM-DD"},
             "end_date": {"type": "string", "description": "Last day, YYYY-MM-DD"},
             "distance_km": {"type": "number", "description": "One-way distance from get_route"},
             "travel_mode": {"type": "string", "enum": ["car", "bus", "train", "flight"]},
             "style": {"type": "string", "enum": ["budget", "mid", "premium"]},
             "user_budget": {"type": "number", "description": "The user's total budget in rupees, "
                             "if they gave one ('4k' = 4000; per person x people if they said per person)"},
             "overrides": {"type": "object", "description": "Rates the user gave, e.g. "
                           "{\"hotel_per_room_night\": 2000}. Keys: " + ", ".join(sorted(OVERRIDABLE))}},
            ["people", "start_date", "end_date", "distance_km", "travel_mode"]),
    _schema("save_preference", "Remember a lasting fact about the user for future trips, "
            "e.g. 'feels cold easily', 'vegetarian', 'lives in Delhi'.",
            {"note": {"type": "string"}}, ["note"]),
    _schema("save_plan", "Save the finished trip plan to a file, when the user asks.",
            {"title": {"type": "string", "description": "e.g. 'Manali 13-16 Dec 2026'"},
             "plan": {"type": "string", "description": "The full plan in markdown"}},
            ["title", "plan"]),
]


class Tools:
    """Runs tools. One instance per user session."""

    def __init__(self, preferences: Preferences, plans_dir: Path, today: date | None = None) -> None:
        self.preferences = preferences
        self.plans_dir = plans_dir
        self.today = today or date.today()
        self.places: dict[str, dict] = {}       # label -> {lat, lon}, filled by find_city
        self._cache: dict[str, tuple[float, str]] = {}
        self.used: list[str] = []
        self.last_plan: Path | None = None
        self.hotel_prices: list[int] = []       # live nightly prices from the last get_hotels

    def run(self, name: str, args: dict) -> str:
        """Run one tool. Any error goes back to the model as text, never as a crash."""
        self.used.append(name)
        handler = getattr(self, f"_{name}", None)
        if handler is None:
            return f"Error: no tool called '{name}'."
        try:
            return handler(**args)
        except (TypeError, ValueError):
            return f"Error: wrong arguments for {name}."
        except httpx.HTTPError as err:
            log.warning("tool %s: external service failed: %s", name, err)
            return f"Error: the service behind {name} is not responding. Tell the user and continue without it."

    # --- 1. find_city ----------------------------------------------------------
    def _find_city(self, name: str) -> str:
        # "Shimla, Himachal": search for "Shimla", then use "Himachal" to pick the match.
        city, *hints = [p.strip() for p in name[:80].split(",") if p.strip()] or [""]
        # The geocoder only knows towns, so regions map to their main town (Goa -> Panjim).
        region = city
        city = REGIONS.get(city.lower(), city)
        data = get_json("https://geocoding-api.open-meteo.com/v1/search",
                        {"name": city, "count": 10, "language": "en", "format": "json"})
        # Users are mostly in India, so Indian matches come first.
        results = sorted(data.get("results") or [], key=lambda r: r.get("country_code") != "IN")
        if not results:
            return f"No place called '{city}' found. Ask the user to check the spelling."
        note = f" ({region} is a region; using its main town {city})" if city != region else ""
        labels = []
        for r in results:
            label = ", ".join(x for x in (r["name"], r.get("admin1"), r.get("country")) if x)
            if label in labels:  # several villages can share a label; keep the first
                continue
            self.places[label] = {"lat": r["latitude"], "lon": r["longitude"]}
            labels.append(label)
        if not hints and city.lower() in FAMOUS:
            hints = [FAMOUS[city.lower()]]
        if hints:
            labels = [l for l in labels if all(h.lower() in l.lower() for h in hints)] or labels
        elif _clear_winner(results):
            labels = [l for l in labels if l.startswith(_clear_winner(results))][:1] or labels
        labels = labels[:1] if note else labels[:5]
        if len(labels) > 1:
            return ("Several places match. If the user already named the state or country, or one "
                    "is the obvious tourist destination, use it without asking. Use a label exactly "
                    "as written:\n" + "\n".join(f"- {l}" for l in labels))
        return f"Found: {labels[0]}{note}"

    # --- 2. get_weather --------------------------------------------------------
    def _get_weather(self, place: str, start_date: str, days: int = 3) -> str:
        place, coords = self._place(place)
        if coords is None:
            return self._unknown()
        try:
            start = date.fromisoformat(start_date)
        except ValueError:
            return "Error: start_date must be YYYY-MM-DD."
        days = int(days)
        last_day = self.today + timedelta(days=FORECAST_DAYS - 1)
        if start < self.today:
            return f"Error: {start_date} is in the past. Today is {self.today}."
        if not 1 <= days <= 7:
            return "Error: days must be 1 to 7."
        end = start + timedelta(days=days - 1)
        if start > last_day:
            return (f"No forecast yet: forecasts only go up to {last_day}. This is still a valid "
                    "trip. Say so, give general advice for that place and month in words "
                    "(no weather table, no invented numbers), and suggest checking closer to the date.")
        note = ""
        if end > last_day:  # part of the trip is forecast: return that part
            note = f"\nNo forecast yet after {last_day}: say so for the later days, don't invent numbers."
            end = last_day
        key = f"weather|{place}|{start}|{end}"
        if cached := self._cached(key):
            return cached
        data = get_json("https://api.open-meteo.com/v1/forecast", {
            "latitude": coords["lat"], "longitude": coords["lon"], "timezone": "auto",
            "start_date": start.isoformat(), "end_date": end.isoformat(),
            "daily": "temperature_2m_min,temperature_2m_max,precipitation_probability_max,"
                     "snowfall_sum,uv_index_max",
        })
        d = data["daily"]
        lines = [f"{place}, altitude {round(data.get('elevation', 0))} m"]
        for i, day in enumerate(d["time"]):
            lines.append(f"{day}: {d['temperature_2m_min'][i]}°C to {d['temperature_2m_max'][i]}°C, "
                         f"rain chance {d['precipitation_probability_max'][i]}%, "
                         f"snow {d['snowfall_sum'][i]} cm, UV {d['uv_index_max'][i]}")
        return self._store(key, "\n".join(lines) + note)

    # --- 3. get_route ----------------------------------------------------------
    def _get_route(self, from_place: str, to_place: str) -> str:
        from_place, a = self._place(from_place)
        to_place, b = self._place(to_place)
        if a is None or b is None:
            return self._unknown()
        key = f"route|{from_place}|{to_place}"
        if cached := self._cached(key):
            return cached
        straight = _haversine_km(a, b)
        if from_place.rsplit(",", 1)[-1] != to_place.rsplit(",", 1)[-1]:  # different countries
            return self._store(key, f"{from_place} -> {to_place} is an international trip "
                                    f"({straight} km in a straight line): plan it as a flight. "
                                    "Live flight fares are not available.")
        try:
            data = get_json(f"https://router.project-osrm.org/route/v1/driving/"
                            f"{a['lon']},{a['lat']};{b['lon']},{b['lat']}", {"overview": "false"})
        except httpx.HTTPStatusError as err:
            if err.response.status_code != 400:
                raise
            data = {}  # OSRM answers 400 when no road connects the two places
        if data.get("code") != "Ok" or not data.get("routes"):
            return self._store(key, f"No road route from {from_place} to {to_place} "
                                    f"(straight line {straight} km). Suggest flying.")
        route = data["routes"][0]
        km, hours = round(route["distance"] / 1000), route["duration"] / 3600
        return self._store(key, f"{from_place} -> {to_place}: {km} km by road, about "
                                f"{hours:.1f} hours of driving without stops (straight line {straight} km).")

    # --- 4. get_hotels ---------------------------------------------------------
    def _get_hotels(self, place: str, check_in: str, check_out: str) -> str:
        place, coords = self._place(place)
        if coords is None:
            return self._unknown()
        try:
            start, end = date.fromisoformat(check_in), date.fromisoformat(check_out)
        except ValueError:
            return "Error: dates must be YYYY-MM-DD."
        if start < self.today or not 1 <= (end - start).days <= 30:
            return "Error: check_in must be today or later, and the stay 1 to 30 nights."
        location = TRIPADVISOR_IDS.get(place.split(",")[0].strip().lower())
        if location is None:
            return (f"No live hotel prices for {place} (not in the supported list). "
                    "Say so; the budget will use an estimated room rate.")
        key = f"hotels|{location}|{start}|{end}"
        if cached := self._cached(key):
            return cached

        hotels = get_json(f"{XOTELO}/list", {"location_key": location, "limit": 10,
                                             "sort": "best_value"})["result"]["list"]

        def cheapest_rate(h: dict):
            data = get_json(f"{XOTELO}/rates", {"hotel_key": h["key"], "chk_in": check_in,
                                               "chk_out": check_out, "currency": "INR"})
            rates = [r for r in ((data.get("result") or {}).get("rates") or []) if r.get("rate")]
            return (h, min(rates, key=lambda r: r["rate"])) if rates else None

        # A shared free API: only 3 requests at a time.
        with ThreadPoolExecutor(max_workers=3) as pool:
            found = [x for x in pool.map(cheapest_rate, hotels[:8]) if x]
        if not found:
            return f"No hotel prices were returned for {place} on those dates. The budget will use an estimate."
        found.sort(key=lambda x: x[1]["rate"])
        self.hotel_prices = [r["rate"] for _, r in found]
        lines = [f"- {h['name']} (rating {h['review_summary']['rating']}, "
                 f"{h['review_summary']['count']} reviews): {inr(r['rate'])}/night on {r['name']}"
                 for h, r in found]
        summary = (f"LIVE hotel prices in {place}, {check_in} to {check_out}, per room per night "
                   f"(cheapest site for each hotel, {len(found)} well-rated hotels):\n" + "\n".join(lines) +
                   f"\nCheapest {inr(self.hotel_prices[0])}, middle "
                   f"{inr(statistics.median(self.hotel_prices))}, highest {inr(self.hotel_prices[-1])}.")
        return self._store(key, summary)

    # --- 5. estimate_budget ----------------------------------------------------
    def _estimate_budget(self, people: int, start_date: str, end_date: str, distance_km: float,
                         travel_mode: str, style: str = "mid", overrides: dict | None = None,
                         user_budget: float | None = None) -> str:
        # Nights are counted by code, not by the model: 13-16 Dec is 3 nights.
        try:
            nights = (date.fromisoformat(end_date) - date.fromisoformat(start_date)).days
        except ValueError:
            return "Error: start_date and end_date must be YYYY-MM-DD."
        people, distance_km = int(people), float(distance_km)
        if not 1 <= people <= 30 or not 1 <= nights <= 30 or not 0 <= distance_km <= 5000:
            return "Error: people 1-30, nights 1-30, distance_km 0-5000."
        if travel_mode not in ("car", "bus", "train", "flight") or style not in ("budget", "mid", "premium"):
            return "Error: travel_mode must be car/bus/train/flight and style budget/mid/premium."

        rate, stay_source = self._rates(style, overrides)
        lines, total = _cost(people, nights, distance_km, travel_mode, rate, stay_source)
        body = "\n".join(f"- {name}: {inr(cost)}  ({how})" for name, cost, how in lines)
        live = "Stay uses live hotel prices; " if "LIVE" in stay_source else ""
        out = (f"Budget for {nights} nights / {nights + 1} days, {style} style. {live}travel, food and "
               f"local costs are estimates from the rates shown, which the user can change.\n{body}\n"
               f"TOTAL: {inr(total)}  =  {inr(total / people)} per person")
        if user_budget:
            out += "\n" + self._budget_check(float(user_budget), total, people, nights,
                                              distance_km, travel_mode, overrides)
        return out

    def _budget_check(self, wanted: float, total: float, people: int, nights: int,
                      distance_km: float, travel_mode: str, overrides: dict | None) -> str:
        """Compare the plan with the user's budget, using code, not the model's judgement."""
        cheap_rate, cheap_source = self._rates("budget", overrides)
        modes = ("flight",) if travel_mode == "flight" else ("car", "bus", "train")
        mode, cheapest = min(((m, _cost(people, nights, distance_km, m, cheap_rate, cheap_source)[1])
                              for m in modes), key=lambda x: x[1])
        how = (f"cheapest version = {mode}, rooms at {inr(cheap_rate['hotel_per_room_night'])}/night, "
               f"food {inr(cheap_rate['food_per_person_day'])} and local "
               f"{inr(cheap_rate['local_per_person_day'])} per person per day")
        head = f"USER BUDGET {inr(wanted)} total ({inr(wanted / people)} per person); {how}. "
        if total <= wanted:
            return head + "VERDICT: FITS. The plan is within the budget."
        if cheapest <= wanted:
            return (head + f"VERDICT: OVER by {inr(total - wanted)}, but the cheapest version "
                    f"(budget hotels, cheapest transport, budget food) costs {inr(cheapest)} and fits. "
                    "Offer that version.")
        return (head + f"VERDICT: UNREALISTIC. Even the cheapest version costs {inr(cheapest)} "
                f"({inr(cheapest / people)} per person), {inr(cheapest - wanted)} more than the budget. "
                "Tell the user plainly. Suggest real ways to cut: fewer nights, day trips without a "
                "hotel, dharamshala or hostel stays, more people per room, or a bigger budget.")

    def _rates(self, style: str, overrides: dict | None) -> tuple[dict, str]:
        rate = {k: (v[style] if isinstance(v, dict) else v) for k, v in RATES.items()}
        stay_source = "estimated rate"
        if self.hotel_prices:  # live prices from get_hotels beat the table
            pick = {"budget": min, "mid": statistics.median, "premium": max}[style]
            rate["hotel_per_room_night"] = round(pick(self.hotel_prices))
            stay_source = f"LIVE {style} price of {len(self.hotel_prices)} hotels"
        for k, v in (overrides or {}).items():
            if k in OVERRIDABLE and isinstance(v, (int, float)) and v >= 0:
                rate[k] = v
                if k == "hotel_per_room_night":
                    stay_source = "your price"
        return rate, stay_source

    # --- 6. save_preference ----------------------------------------------------
    def _save_preference(self, note: str) -> str:
        return self.preferences.add(note)

    # --- 7. save_plan ----------------------------------------------------------
    def _save_plan(self, title: str, plan: str) -> str:
        if not plan.strip() or len(plan) > 30_000:
            return "Error: the plan must be 1 to 30,000 characters."
        # The file name is letters and digits only, so it always lands inside the plans folder.
        slug = re.sub(r"[^a-z0-9]+", "-", title.lower()).strip("-")[:50] or "trip"
        self.plans_dir.mkdir(parents=True, exist_ok=True)
        path = self.plans_dir / f"{slug}.md"
        path.write_text(f"# {title.strip()}\n\n{plan.strip()}\n", encoding="utf-8")
        self.last_plan = path
        return f"Saved the plan to {path}"

    # --- helpers ---------------------------------------------------------------
    def _place(self, place: str) -> tuple[str, dict | None]:
        """Look up a place found by find_city, forgiving a small typo ("Shimna" -> "Shimla")."""
        if place in self.places:
            return place, self.places[place]
        # Compare without case and extra spaces: "Bodhi Gaya , Bihar" -> "Bodh Gaya, Bihar, India"
        by_key = {_norm(label): label for label in self.places}
        close = difflib.get_close_matches(_norm(place), list(by_key), n=1, cutoff=0.85)
        return (by_key[close[0]], self.places[by_key[close[0]]]) if close else (place, None)

    def _unknown(self) -> str:
        """Error for a place label the model got wrong, listing the right ones so it can fix it."""
        known = "; ".join(self.places) or "none yet"
        return f"Error: unknown place. Use a label exactly as find_city returned it. Known places: {known}"

    def _cached(self, key: str) -> str | None:
        hit = self._cache.get(key)
        if hit and time.monotonic() - hit[0] < CACHE_SECONDS:
            log.info("cache hit: %s", key)
            return hit[1]
        return None

    def _store(self, key: str, value: str) -> str:
        self._cache[key] = (time.monotonic(), value)
        return value


def _cost(people: int, nights: int, distance_km: float, mode: str, rate: dict,
          stay_source: str) -> tuple[list[tuple[str, float, str]], float]:
    """The budget lines and total. Plain arithmetic, so it can be tested exactly."""
    days, rooms, round_trip = nights + 1, math.ceil(people / PEOPLE_PER_ROOM), 2 * distance_km
    if mode == "car":
        cars = math.ceil(people / PEOPLE_PER_CAR)
        travel = cars * round_trip * rate["car_per_km"]
        note = f"{cars} car(s) x {round_trip:.0f} km round trip x {inr(rate['car_per_km'])}/km"
    elif mode == "flight":
        travel = people * 2 * rate["flight_per_person_one_way"]
        note = f"{people} people x 2 flights x {inr(rate['flight_per_person_one_way'])}"
    else:
        per_km = rate[f"{mode}_per_person_km"]
        travel = people * round_trip * per_km
        note = f"{people} people x {round_trip:.0f} km x {inr(per_km)}/km by {mode}"
    lines = [
        ("Travel", travel, note),
        ("Stay", rooms * nights * rate["hotel_per_room_night"],
         f"{rooms} room(s) x {nights} nights x {inr(rate['hotel_per_room_night'])}, {stay_source}"),
        ("Food", people * days * rate["food_per_person_day"],
         f"{people} people x {days} days x {inr(rate['food_per_person_day'])}"),
        ("Local cabs & entry fees", people * days * rate["local_per_person_day"],
         f"{people} people x {days} days x {inr(rate['local_per_person_day'])}"),
    ]
    subtotal = sum(cost for _, cost, _ in lines)
    lines.append(("Buffer (10%)", subtotal * BUFFER, "for surprises"))
    return lines, subtotal * (1 + BUFFER)


def _clear_winner(results: list[dict]) -> str | None:
    """'Name, State' of the match that is clearly the big city (Delhi; Udaipur in Rajasthan;
    Dubai in the UAE rather than a village called Dubai in UP), so the user isn't asked."""
    ranked = sorted(results, key=lambda r: r.get("population") or 0, reverse=True)
    top = ranked[0].get("population") or 0
    second = (ranked[1].get("population") or 0) if len(ranked) > 1 else 0
    if top >= 100_000 and second < top / 5:
        return ", ".join(x for x in (ranked[0]["name"], ranked[0].get("admin1")) if x)
    return None


def _norm(label: str) -> str:
    return re.sub(r"\s*,\s*", ", ", " ".join(label.lower().split()))


def _haversine_km(a: dict, b: dict) -> int:
    lat1, lon1, lat2, lon2 = map(math.radians, (a["lat"], a["lon"], b["lat"], b["lon"]))
    h = math.sin((lat2 - lat1) / 2) ** 2 + math.cos(lat1) * math.cos(lat2) * math.sin((lon2 - lon1) / 2) ** 2
    return round(2 * 6371 * math.asin(math.sqrt(h)))


def short_args(args: dict) -> str:
    """For logs: arguments in one short line."""
    return json.dumps(args, ensure_ascii=False)[:120]
