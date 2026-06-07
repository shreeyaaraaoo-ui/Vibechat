import json
import os
import re
from datetime import datetime, timedelta, timezone
from urllib.error import HTTPError
from urllib.parse import urlencode
from urllib.request import Request, urlopen

from dotenv import load_dotenv
from langchain_community.tools import DuckDuckGoSearchResults
from langchain_community.utilities import DuckDuckGoSearchAPIWrapper
from langchain_core.tools import Tool, tool

load_dotenv()

WMO_WEATHER = {
    0: "Clear sky",
    1: "Mainly clear",
    2: "Partly cloudy",
    3: "Overcast",
    45: "Foggy",
    48: "Foggy",
    51: "Light drizzle",
    53: "Drizzle",
    55: "Heavy drizzle",
    61: "Light rain",
    63: "Rain",
    65: "Heavy rain",
    71: "Light snow",
    73: "Snow",
    80: "Rain showers",
    81: "Rain showers",
    95: "Thunderstorm",
}


def _http_get(url: str, headers: dict | None = None) -> dict | list:
    req = Request(url, headers=headers or {"User-Agent": "vibehack-hangout-agent/1.0"})
    with urlopen(req, timeout=20) as resp:
        return json.loads(resp.read().decode())


def _http_get_text(url: str, headers: dict | None = None) -> tuple[int, str]:
    req = Request(url, headers=headers or {"User-Agent": "vibehack-hangout-agent/1.0"})
    try:
        with urlopen(req, timeout=20) as resp:
            return resp.status, resp.read().decode()
    except HTTPError as exc:
        return exc.code, exc.read().decode()


def _parse_when(when: str) -> tuple[str, str]:
    """Return ISO start/end datetimes for event searches."""
    when = (when or "today").strip().lower()
    now = datetime.now().astimezone()
    start = now.replace(hour=0, minute=0, second=0, microsecond=0)
    end = start.replace(hour=23, minute=59, second=59)

    if when in {"tonight", "this_evening", "evening"}:
        start = now.replace(hour=17, minute=0, second=0, microsecond=0)
        end = start.replace(hour=23, minute=59, second=59)
    elif when in {"this_week", "week", "weekend"}:
        end = start + timedelta(days=7)
        end = end.replace(hour=23, minute=59, second=59)
    elif when not in {"today", ""}:
        try:
            day = datetime.strptime(when, "%Y-%m-%d").date()
            start = datetime.combine(day, datetime.min.time()).replace(tzinfo=now.tzinfo)
            end = start.replace(hour=23, minute=59, second=59)
        except ValueError:
            pass

    return start.isoformat(), end.isoformat()


def _to_utc_z(iso: str) -> str:
    dt = datetime.fromisoformat(iso)
    if dt.tzinfo is None:
        dt = dt.replace(tzinfo=datetime.now().astimezone().tzinfo)
    return dt.astimezone(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def _geocode_city(city: str) -> tuple[float, float, str] | None:
    params = urlencode({"name": city.strip(), "count": 5, "language": "en", "format": "json"})
    data = _http_get(f"https://geocoding-api.open-meteo.com/v1/search?{params}")
    results = data.get("results") or []
    if not results:
        return None

    preferred = None
    for row in results:
        if row.get("country_code") == "GB" and "brighton" in row.get("name", "").lower():
            preferred = row
            break
    row = preferred or results[0]
    return row["latitude"], row["longitude"], row.get("name", city)


def _eventbrite_token_ok() -> bool:
    token = os.getenv("EVENTBRITE_TOKEN", "").strip()
    if not token:
        return False
    status, _ = _http_get_text(
        "https://www.eventbriteapi.com/v3/users/me/",
        headers={"Authorization": f"Bearer {token}"},
    )
    return status == 200


def _parse_ddg_event_results(raw: str, prefer_eventbrite: bool = True) -> list[dict]:
    events = []
    pattern = r"snippet:\s*(.*?),\s*title:\s*(.*?),\s*link:\s*(https?://[^\s,]+)"
    for snippet, title, link in re.findall(pattern, raw, re.DOTALL):
        link = link.strip()
        if prefer_eventbrite and "eventbrite" not in link.lower():
            continue
        title = title.strip()
        title = re.sub(r"\s*[-–|]\s*Eventbrite.*$", "", title, flags=re.IGNORECASE)
        events.append(
            {
                "title": title,
                "start": None,
                "venue": "Brighton",
                "url": link,
                "summary": re.sub(r"\s+", " ", snippet.strip())[:160],
            }
        )
    events.sort(key=lambda e: (0 if "/e/" in (e.get("url") or "") else 1))
    return events[:5]


def _fallback_event_search(query: str, when: str, event_pages_only: bool = False) -> str:
    wrapper = DuckDuckGoSearchAPIWrapper(max_results=5)
    search = DuckDuckGoSearchResults(api_wrapper=wrapper)
    when_hint = {
        "tonight": "tonight",
        "this_evening": "tonight",
        "evening": "tonight",
        "this_week": "this week",
        "weekend": "this weekend",
    }.get(when, "today")
    site = "site:eventbrite.co.uk/e/" if event_pages_only else "site:eventbrite.co.uk"
    q = f"Brighton and Hove events {when_hint} {query} {site}".strip()
    return search.run(q)


def _ticketmaster_events(query: str, when: str) -> list[dict]:
    api_key = os.getenv("TICKETMASTER_API_KEY", "").strip()
    if not api_key:
        return []

    start_iso, end_iso = _parse_when(when)
    params = {
        "apikey": api_key,
        "city": "Brighton",
        "countryCode": "GB",
        "size": 5,
        "sort": "date,asc",
        "startDateTime": _to_utc_z(start_iso),
        "endDateTime": _to_utc_z(end_iso),
    }
    if query.strip():
        params["keyword"] = query.strip()

    url = f"https://app.ticketmaster.com/discovery/v2/events.json?{urlencode(params)}"
    status, body = _http_get_text(url)
    if status != 200:
        return []

    data = json.loads(body)
    events = []
    for item in data.get("_embedded", {}).get("events", [])[:5]:
        venue = (item.get("_embedded") or {}).get("venues", [{}])[0]
        start = (item.get("dates") or {}).get("start") or {}
        events.append(
            {
                "title": item.get("name", "Event"),
                "start": start.get("localDate", "") + (" " + start.get("localTime", "") if start.get("localTime") else ""),
                "venue": venue.get("name") or "Brighton",
                "url": item.get("url"),
                "summary": (item.get("pleaseNote") or item.get("info") or "")[:160],
            }
        )
    return events


def _brighton_events_search(query: str, when: str) -> dict:
    eventbrite_connected = _eventbrite_token_ok()

    ticketmaster_events = _ticketmaster_events(query, when)
    if ticketmaster_events:
        return {
            "source": "ticketmaster",
            "when": when,
            "eventbrite_connected": eventbrite_connected,
            "events": ticketmaster_events,
        }

    raw = _fallback_event_search(query, when)
    events = _parse_ddg_event_results(raw, prefer_eventbrite=True)
    if not any("/e/" in (e.get("url") or "") for e in events):
        raw_pages = _fallback_event_search(query, when, event_pages_only=True)
        page_events = _parse_ddg_event_results(raw_pages, prefer_eventbrite=True)
        if page_events:
            events = page_events + events
            events.sort(key=lambda e: (0 if "/e/" in (e.get("url") or "") else 1))
            events = events[:5]
    if not events:
        events = _parse_ddg_event_results(raw, prefer_eventbrite=False)

    note = (
        "Eventbrite's public search API was shut down in 2020. "
        "Your Eventbrite token is connected, but Brighton listings are fetched via Eventbrite web results."
        if eventbrite_connected
        else "Add EVENTBRITE_TOKEN to .env to verify your Eventbrite account (optional). "
        "Brighton listings use Eventbrite web search because the old Eventbrite search API no longer exists."
    )

    return {
        "source": "eventbrite_web",
        "when": when,
        "eventbrite_connected": eventbrite_connected,
        "events": events,
        "note": note,
    }


def fetch_brighton_events(query: str = "", when: str = "tonight") -> dict:
    """Public helper for server-side event lookup (bypasses LLM hallucination)."""
    return _brighton_events_search(query, when)


def infer_event_when(user_input: str, events_script_step: bool = False) -> str:
    lower = user_input.lower()
    if any(w in lower for w in ("tonight", "this evening", "on later", "later tonight")):
        return "tonight"
    if any(w in lower for w in ("weekend", "this week")):
        return "this_week"
    if events_script_step:
        return "tonight"
    return "today"


def wants_brighton_events(user_input: str, events_script_step: bool = False) -> bool:
    if events_script_step:
        return True
    lower = user_input.lower()
    triggers = (
        "tonight", "what's on", "whats on", "what is on",
        "events", "gig", "gigs", "happening", "on later", "anything on",
    )
    return any(t in lower for t in triggers)


def format_events_reply(events: list[dict], when: str = "tonight") -> str:
    if not events:
        return (
            "I couldn't pull live Eventbrite listings right now. "
            "Try browsing https://www.eventbrite.co.uk/d/united-kingdom--brighton-and-hove/events/"
        )

    when_label = {"tonight": "tonight", "today": "today", "this_week": "this week"}.get(when, when)
    lines = [f"Here's what's on in Brighton {when_label} — tap a link to open Eventbrite:"]
    for event in events[:3]:
        title = event.get("title") or "Event"
        if len(title) > 70:
            title = title[:67] + "..."
        summary = event.get("summary") or "See Eventbrite for details"
        url = event.get("url") or ""
        start = event.get("start")
        extra = f" ({start})" if start else ""
        if url:
            lines.append(f"**{title}**{extra} — {summary}\n[Open on Eventbrite]({url})")
        else:
            lines.append(f"**{title}**{extra} — {summary}")
    return "\n\n".join(lines)


@tool
def get_weather(city: str, date: str = "") -> str:
    """Get a weather forecast for a city on a specific date.

    Use this when the group is picking a hangout date or destination and you need
    real forecast info (temperature, rain chance, conditions).

    Args:
        city: City name, e.g. Brighton, London, Manchester
        date: ISO date YYYY-MM-DD, or leave empty for today
    """
    try:
        geo = _geocode_city(city)
        if not geo:
            return json.dumps({"error": f"Could not find city: {city}", "city": city})

        lat, lon, label = geo
        target = date.strip() if date else datetime.now().strftime("%Y-%m-%d")
        try:
            datetime.strptime(target, "%Y-%m-%d")
        except ValueError:
            target = datetime.now().strftime("%Y-%m-%d")

        params = urlencode(
            {
                "latitude": lat,
                "longitude": lon,
                "daily": "weathercode,temperature_2m_max,temperature_2m_min,precipitation_probability_max",
                "timezone": "auto",
                "start_date": target,
                "end_date": target,
            }
        )
        forecast = _http_get(f"https://api.open-meteo.com/v1/forecast?{params}")
        daily = forecast.get("daily") or {}
        if not daily.get("time"):
            return json.dumps({"error": "No forecast returned", "city": label})

        code = daily["weathercode"][0]
        result = {
            "city": label,
            "date": daily["time"][0],
            "conditions": WMO_WEATHER.get(code, f"Code {code}"),
            "temp_high_c": daily["temperature_2m_max"][0],
            "temp_low_c": daily["temperature_2m_min"][0],
            "rain_chance_pct": daily["precipitation_probability_max"][0],
        }
        return json.dumps(result)
    except Exception as exc:
        return json.dumps({"error": str(exc), "city": city})


@tool
def search_brighton_events(query: str = "", when: str = "today") -> str:
    """Search for real events happening in Brighton, UK (Eventbrite listings + optional Ticketmaster).

    Use when the group asks what's on today, tonight, this weekend, gigs, markets,
    or spontaneous plans while they are in Brighton.

    Args:
        query: Optional keyword, e.g. music, comedy, market, club
        when: today, tonight, this_week, or YYYY-MM-DD
    """
    try:
        payload = _brighton_events_search(query, when)
        if not payload.get("events"):
            payload["error"] = "No events found for that time window. Try tonight or this_week."
        return json.dumps(payload)
    except Exception as exc:
        return json.dumps({"error": str(exc), "when": when, "events": []})


wrapper = DuckDuckGoSearchAPIWrapper(max_results=3)
search = DuckDuckGoSearchResults(api_wrapper=wrapper)
search_tool = Tool(
    name="search",
    func=search.run,
    description=(
        "General web search for hangout ideas, trending activities, restaurants, "
        "or travel tips when no dedicated weather or events tool applies."
    ),
)

PLANNING_TOOLS = [search_tool, get_weather]
DAY_OF_TOOLS = [search_tool, search_brighton_events]
