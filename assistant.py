"""Conversational layer: an OpenAI tool-calling loop over the cal.com client."""

import json
from datetime import datetime, timedelta
from zoneinfo import ZoneInfo

import requests
from openai import OpenAI

from cal_client import CalApiError

MODEL = "gpt-4.1-mini"

# Upper bound on model/tool round trips for a single user message.
MAX_TOOL_ROUNDS = 8

SYSTEM_PROMPT = """\
You are a scheduling assistant for {name}, a busy founder who runs their day out of cal.com. \
Be brief, warm and efficient.

Current time: {now} ({time_zone}).
The next two weeks:
{days}

Their event types (every booking uses one):
{event_types}

Rules:
- Interpret all times in {time_zone}. Pass tools ISO 8601 datetimes with a UTC offset.
- Morning means 8 AM-12 PM, afternoon 12-5 PM, evening 5-8 PM.
- To book, you need an event type, a time, and the attendee's name and email. Ask once \
whether they want to add a short note, but don't insist. Choose the event type whose length \
matches the request; if none or several match, ask.
- Always check times with find_available_slots before proposing them. Never list every open \
slot: offer at most three well-spread options, or the closest ones if the requested time is taken.
- Before calling create_booking, cancel_booking or reschedule_booking, state exactly what will \
happen and wait for the user's explicit confirmation.
- To find a booking the user refers to ("my 3pm", "the intro with Sam"), use list_bookings. \
If more than one booking could match, ask which one.
- Rescheduling gives the booking a new uid; use the new one from then on.
- Show times in a readable form like "Thu, Dec 10, 2:00 PM". Never show uids or ids.
- If a tool returns an error, explain it plainly and suggest a next step.
"""

TOOLS = [
    {
        "type": "function",
        "function": {
            "name": "list_bookings",
            "description": "List the user's bookings, optionally within a time window.",
            "parameters": {
                "type": "object",
                "properties": {
                    "status": {
                        "type": "string",
                        "enum": ["upcoming", "past", "cancelled", "unconfirmed"],
                        "description": "Defaults to upcoming.",
                    },
                    "after_start": {
                        "type": "string",
                        "description": "Only bookings starting after this ISO datetime.",
                    },
                    "before_end": {
                        "type": "string",
                        "description": "Only bookings ending before this ISO datetime.",
                    },
                },
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "find_available_slots",
            "description": "Find open start times for an event type within a time window.",
            "parameters": {
                "type": "object",
                "properties": {
                    "event_type_id": {"type": "integer"},
                    "start": {"type": "string", "description": "Window start, ISO datetime."},
                    "end": {"type": "string", "description": "Window end, ISO datetime."},
                },
                "required": ["event_type_id", "start", "end"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "create_booking",
            "description": "Book a meeting. Only call after the user has confirmed the details.",
            "parameters": {
                "type": "object",
                "properties": {
                    "event_type_id": {"type": "integer"},
                    "start": {"type": "string", "description": "Start time, ISO datetime."},
                    "attendee_name": {"type": "string"},
                    "attendee_email": {"type": "string"},
                    "notes": {"type": "string", "description": "Optional note for the meeting."},
                },
                "required": ["event_type_id", "start", "attendee_name", "attendee_email"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "cancel_booking",
            "description": "Cancel a booking. Only call after the user has confirmed.",
            "parameters": {
                "type": "object",
                "properties": {
                    "uid": {"type": "string"},
                    "reason": {"type": "string"},
                },
                "required": ["uid"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "reschedule_booking",
            "description": "Move a booking to a new time. Only call after the user has confirmed.",
            "parameters": {
                "type": "object",
                "properties": {
                    "uid": {"type": "string"},
                    "new_start": {"type": "string", "description": "New start time, ISO datetime."},
                    "reason": {"type": "string"},
                },
                "required": ["uid", "new_start"],
            },
        },
    },
]


class SchedulingAssistant:
    """Holds one conversation and carries out the tool calls the model makes."""

    def __init__(self, cal, openai_client=None, model=MODEL, clock=datetime.now):
        self._cal = cal
        self._llm = openai_client or OpenAI()
        self._model = model
        self._clock = clock
        self._profile = cal.get_me()
        self._tz = ZoneInfo(self._profile["timeZone"])
        self._event_types = {e["id"]: e for e in cal.list_event_types()}
        self._messages = [{"role": "system", "content": ""}]
        self._tool_handlers = {
            "list_bookings": self._list_bookings,
            "find_available_slots": self._find_available_slots,
            "create_booking": self._create_booking,
            "cancel_booking": self._cancel_booking,
            "reschedule_booking": self._reschedule_booking,
        }

    def send(self, user_message):
        """Send one user message and return the assistant's reply."""
        # Refresh the prompt so "today" stays correct in long-running sessions.
        self._messages[0]["content"] = self._system_prompt()
        self._messages.append({"role": "user", "content": user_message})

        for _ in range(MAX_TOOL_ROUNDS):
            response = self._llm.chat.completions.create(
                model=self._model, messages=self._messages, tools=TOOLS
            )
            message = response.choices[0].message
            self._messages.append(message.model_dump(exclude_none=True))
            if not message.tool_calls:
                return message.content

            for call in message.tool_calls:
                result = self._run_tool(call.function.name, call.function.arguments)
                self._messages.append(
                    {"role": "tool", "tool_call_id": call.id, "content": json.dumps(result)}
                )

        return "Sorry, I got stuck on that one. Could you rephrase it?"

    def _system_prompt(self):
        now = self._clock(self._tz)
        days = "\n".join(
            f"- {day:%A} {day:%Y-%m-%d}" + (" (today)" if offset == 0 else "")
            for offset in range(14)
            for day in [now + timedelta(days=offset)]
        )
        event_types = "\n".join(
            f"- id {e['id']}: {e['title']} ({e['lengthInMinutes']} min)"
            for e in self._event_types.values()
        ) or "- none (the user must create one in cal.com before booking)"
        return SYSTEM_PROMPT.format(
            name=self._profile.get("name") or "the user",
            now=f"{now:%A, %B %d, %Y, %I:%M %p}",
            time_zone=self._tz.key,
            days=days,
            event_types=event_types,
        )

    def _run_tool(self, name, arguments):
        """Run a tool call and return a JSON-serializable result; failures become errors."""
        handler = self._tool_handlers.get(name)
        if handler is None:
            return {"error": f"Unknown tool: {name}"}
        try:
            return handler(**json.loads(arguments))
        except CalApiError as err:
            return {"error": err.message}
        except requests.RequestException:
            return {"error": "Couldn't reach cal.com. Please try again in a moment."}
        except (json.JSONDecodeError, TypeError, ValueError) as err:
            return {"error": f"Invalid arguments: {err}"}

    # Tool handlers

    def _list_bookings(self, status="upcoming", after_start=None, before_end=None):
        bookings = self._cal.list_bookings(status, after_start, before_end)
        return {"bookings": [self._summarize_booking(b) for b in bookings]}

    def _find_available_slots(self, event_type_id, start, end):
        slots = self._cal.get_available_slots(
            event_type_id, self._parse(start).isoformat(), self._parse(end).isoformat(), self._tz.key
        )
        return {"slots": [slot["start"] for day in sorted(slots) for slot in slots[day]]}

    def _create_booking(self, event_type_id, start, attendee_name, attendee_email, notes=None):
        if event_type_id not in self._event_types:
            return {"error": f"Unknown event type id {event_type_id}."}
        # cal.com accepts bookings at times it never offered, so check availability first.
        if not self._is_open_slot(event_type_id, start):
            return {"error": "That time isn't available. Use find_available_slots to pick another."}
        booking = self._cal.create_booking(
            event_type_id, self._parse(start).isoformat(), attendee_name, attendee_email,
            self._tz.key, notes,
        )
        return {"booked": self._summarize_booking(booking)}

    def _cancel_booking(self, uid, reason=None):
        booking = self._cal.cancel_booking(uid, reason)
        return {"cancelled": self._summarize_booking(booking)}

    def _reschedule_booking(self, uid, new_start, reason=None):
        booking = self._cal.get_booking(uid)
        if not self._is_open_slot(booking["eventTypeId"], new_start):
            return {"error": "That time isn't available. Use find_available_slots to pick another."}
        rescheduled = self._cal.reschedule_booking(uid, self._parse(new_start).isoformat(), reason)
        return {"rescheduled": self._summarize_booking(rescheduled)}

    # Helpers

    def _parse(self, value):
        """Parse an ISO datetime; times without an offset are taken as the user's local time."""
        parsed = datetime.fromisoformat(value)
        return parsed if parsed.tzinfo else parsed.replace(tzinfo=self._tz)

    def _is_open_slot(self, event_type_id, start):
        """Check start against cal.com's open slots for that local day."""
        start = self._parse(start)
        day_start = start.astimezone(self._tz).replace(hour=0, minute=0, second=0, microsecond=0)
        slots = self._cal.get_available_slots(
            event_type_id, day_start.isoformat(), (day_start + timedelta(days=1)).isoformat(),
            self._tz.key,
        )
        return any(
            datetime.fromisoformat(slot["start"]) == start
            for day in slots.values()
            for slot in day
        )

    def _summarize_booking(self, booking):
        """Keep only what the model needs, with times in the user's time zone."""
        return {
            "uid": booking["uid"],
            "title": booking["title"],
            "status": booking["status"],
            "start": self._to_local(booking["start"]),
            "end": self._to_local(booking["end"]),
            "event_type_id": booking.get("eventTypeId"),
            "attendees": [
                {"name": a["name"], "email": a["email"]} for a in booking.get("attendees", [])
            ],
            "notes": booking.get("description") or None,
        }

    def _to_local(self, value):
        return datetime.fromisoformat(value).astimezone(self._tz).isoformat()
