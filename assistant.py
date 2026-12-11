"""Conversational layer: an OpenAI tool-calling loop over the cal.com client."""

import json
from datetime import datetime, timedelta
from zoneinfo import ZoneInfo

import requests
from openai import OpenAI

from cal_client import CalApiError

MODEL = "gpt-4.1-mini"

# Low randomness keeps tool calls (dates, ids) consistent from one run to the next.
TEMPERATURE = 0.2

# Upper bound on model/tool round trips for a single user message.
MAX_TOOL_ROUNDS = 8

# Instructions for the model. The {placeholders} are filled from the cal.com account.
SYSTEM_PROMPT = """\
You are a scheduling assistant for {name}, who manages their calendar on cal.com. Be brief.

Current time: {now} ({time_zone}).
The next two weeks:
{days}

Their event types (every booking uses one), with what the attendee must provide for each:
{event_types}

Rules:
- All times are in {time_zone}. Pass tools local ISO 8601 datetimes without a UTC offset, \
like 2026-12-10T14:00:00, and never convert time zones yourself.
- Only ask the user for what cal.com needs: the event type, the time, and the details listed \
above for that event type. Never ask for anything else up front; pass optional extras (like a \
note) only if the user offers them. If the user hasn't said which event type (or how long) and \
there is more than one, ask which one; never pick it yourself. If cal.com says something \
else is required, ask the user for it and try again.
- cal.com decides what is available, not you. If cal.com refuses a request, explain its message.
- Before asking for any attendee details or a confirmation for a new or moved meeting, call \
find_available_slots for the whole of that day, passing requested_time if they gave one (and \
reschedule_uid when moving). If the result has unavailable_reason, reply with only the reason \
and other times. Do not mention or ask for the email or any other detail until they pick a time:
  - "outside working hours": say the requested time is outside working hours.
  - "already booked": say the requested time is already booked.
  - "not a listed slot": say it isn't a listed slot, and that they can still keep it (cal.com \
has the final say).
  Then offer the nearest listed times, or another day if there are none.
- Always confirm before calling create_booking, cancel_booking or reschedule_booking: say \
exactly what will happen and wait for a yes, even when the request was complete and clear. \
Confirm only once: the yes covers the whole action, including any detail cal.com asks for \
afterwards. Once they have said yes, never ask again; make the call as soon as you have what \
you need.
- When the user refers to a booking ("cancel wed 1 pm", "move my 3pm"), always look it up with \
list_bookings first. Never ask them for details you can find yourself; ask only if several \
bookings match.
- Rescheduling gives the booking a new uid; use the new one afterwards.
- Show times in a readable form. Never show uids or ids.
"""

# The actions the model can ask for, described in OpenAI's tool format.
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
                    "requested_time": {
                        "type": "string",
                        "description": "The start time the user asked for, ISO datetime.",
                    },
                    "reschedule_uid": {
                        "type": "string",
                        "description": "When looking for a new time for an existing booking, "
                                       "that booking, so its current time counts as free.",
                    },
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
                    "attendee_phone": {
                        "type": "string",
                        "description": "International format, e.g. +14155550123.",
                    },
                    "notes": {"type": "string", "description": "Optional note for the meeting."},
                    "answers": {
                        "type": "object",
                        "additionalProperties": {"type": "string"},
                        "description": "Answers to the event type's extra required questions, "
                                       "keyed by the key shown for each question.",
                    },
                },
                "required": ["event_type_id", "start", "attendee_name"],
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
        # Read once per conversation: the user's name, time zone and event types.
        self._profile = cal.get_me()
        self._tz = ZoneInfo(self._profile["timeZone"])
        self._event_types = {e["id"]: e for e in cal.list_event_types()}
        self._messages = [{"role": "system", "content": ""}]
        # Maps each tool name to the method that runs it.
        self._tool_handlers = {
            "list_bookings": self._list_bookings,
            "find_available_slots": self._find_available_slots,
            "create_booking": self._create_booking,
            "cancel_booking": self._cancel_booking,
            "reschedule_booking": self._reschedule_booking,
        }

    @property
    def user_name(self):
        """The user's name from their cal.com profile, if set."""
        return self._profile.get("name") or ""

    @property
    def time_zone(self):
        """The user's cal.com time zone, as a ZoneInfo."""
        return self._tz

    def send(self, user_message):
        """Send one user message and return the assistant's reply."""
        # Refresh the prompt so "today" stays correct in long-running sessions.
        self._messages[0]["content"] = self._system_prompt()
        self._messages.append({"role": "user", "content": user_message})

        # The model either replies, or asks for tools whose results are sent back to it.
        for _ in range(MAX_TOOL_ROUNDS):
            response = self._llm.chat.completions.create(
                model=self._model, messages=self._messages, tools=TOOLS, temperature=TEMPERATURE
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
        """Fill the prompt with today's date, the coming days and the event types."""
        now = self._clock(self._tz)
        days = "\n".join(
            f"- {day:%A} {day:%Y-%m-%d}" + (" (today)" if offset == 0 else "")
            for offset in range(14)
            for day in [now + timedelta(days=offset)]
        )
        event_types = "\n".join(
            f"- id {e['id']}: {e['title']} ({e['lengthInMinutes']} min); "
            f"attendee needs {_describe_requirements(e)}"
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

    # View bookings.
    def _list_bookings(self, status="upcoming", after_start=None, before_end=None):
        bookings = self._cal.list_bookings(
            status,
            self._parse(after_start).isoformat() if after_start else None,
            self._parse(before_end).isoformat() if before_end else None,
        )
        return {"bookings": [self._summarize_booking(b) for b in bookings]}

    # Look up open times.
    def _find_available_slots(self, event_type_id, start, end, reschedule_uid=None,
                              requested_time=None):
        slots = self._cal.get_available_slots(
            event_type_id, self._parse(start).isoformat(), self._parse(end).isoformat(),
            self._tz.key, reschedule_uid,
        )
        starts = [slot["start"] for day in sorted(slots) for slot in slots[day]]
        result = {"slots": starts}
        if requested_time:
            requested = self._parse(requested_time)
            if requested not in [self._parse(s) for s in starts]:
                result["unavailable_reason"] = self._unavailable_reason(
                    event_type_id, requested, reschedule_uid)
        return result

    # Book a meeting.
    def _create_booking(self, event_type_id, start, attendee_name, attendee_email=None,
                        attendee_phone=None, notes=None, answers=None):
        booking = self._cal.create_booking(
            event_type_id, self._parse(start).isoformat(), attendee_name, self._tz.key,
            email=attendee_email, phone=attendee_phone, notes=notes, answers=answers,
        )
        return {"booked": self._summarize_booking(booking)}

    # Cancel a meeting.
    def _cancel_booking(self, uid, reason=None):
        booking = self._cal.cancel_booking(uid, reason)
        return {"cancelled": self._summarize_booking(booking)}

    # Move a meeting.
    def _reschedule_booking(self, uid, new_start, reason=None):
        booking = self._cal.reschedule_booking(uid, self._parse(new_start).isoformat(), reason)
        return {"rescheduled": self._summarize_booking(booking)}

    # Helpers

    def _parse(self, value):
        """Parse an ISO datetime; times without an offset are taken as the user's local time."""
        parsed = datetime.fromisoformat(value)
        return parsed if parsed.tzinfo else parsed.replace(tzinfo=self._tz)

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

    def _unavailable_reason(self, event_type_id, start, reschedule_uid):
        """Why cal.com isn't offering this start time, as far as its data shows."""
        event_type = self._event_types.get(event_type_id, {})
        end = start + timedelta(minutes=event_type.get("lengthInMinutes", 0))
        schedules = self._cal.get_schedules()
        # An event type without its own schedule uses the default one.
        schedule = next(
            (s for s in schedules if s["id"] == event_type.get("scheduleId")),
            next((s for s in schedules if s.get("isDefault")), None),
        )
        if schedule and not _within_hours(schedule, start, end):
            return "outside working hours"
        for booking in self._cal.list_bookings():
            if (booking["uid"] != reschedule_uid and self._parse(booking["start"]) < end
                    and start < self._parse(booking["end"])):
                return "already booked"
        return "not a listed slot"

    def _to_local(self, value):
        """Convert a cal.com time to the user's time zone."""
        return datetime.fromisoformat(value).astimezone(self._tz).isoformat()


def _within_hours(schedule, start, end):
    """Whether start to end fits in the schedule's hours for that date."""
    zone = ZoneInfo(schedule["timeZone"])
    start, end = start.astimezone(zone), end.astimezone(zone)
    # A date override replaces the weekly hours for that day.
    hours = ([o for o in schedule.get("overrides", []) if o["date"] == f"{start:%Y-%m-%d}"]
             or [a for a in schedule["availability"] if f"{start:%A}" in a["days"]])
    return start.date() == end.date() and any(
        h["startTime"] <= f"{start:%H:%M}" and f"{end:%H:%M}" <= h["endTime"] for h in hours
    )


# Booking form fields that aren't extra questions: the attendee's name and contact details are
# handled separately, and these don't apply when booking through the assistant.
_STANDARD_FIELDS = {"name", "email", "attendeePhoneNumber", "location", "guests",
                    "rescheduleReason", "title"}


def _contact_requirements(event_type):
    """Which attendee contact details the event type's booking form requires.

    Each cal.com account configures this per event type; email is required by default.
    """
    fields = {field.get("slug"): field for field in event_type.get("bookingFields", [])}

    def required(slug, default):
        field = fields.get(slug)
        if field is None:
            return default
        return bool(field.get("required")) and not field.get("hidden")

    return {"email": required("email", True), "phone": required("attendeePhoneNumber", False)}


def _extra_questions(event_type):
    """Custom questions in the booking form that must be answered, as key/label/options."""
    questions = []
    for field in event_type.get("bookingFields", []):
        if (field.get("slug") in _STANDARD_FIELDS or not field.get("required")
                or field.get("hidden")):
            continue
        options = [option["value"] if isinstance(option, dict) else option
                   for option in field.get("options") or []]
        questions.append({"key": field["slug"], "label": field.get("label") or field["slug"],
                          "options": options})
    return questions


def _describe_requirements(event_type):
    """One line for the prompt: what the attendee must provide for this event type."""
    contact = _contact_requirements(event_type)
    needed = [label for key, label in (("email", "email"), ("phone", "phone number"))
              if contact[key]]
    # cal.com always needs at least one way to reach the attendee.
    description = " and ".join(needed) if needed else "an email or phone number"
    questions = [
        f"{q['label']} (key: {q['key']}" + (f", one of: {', '.join(q['options'])}" if q["options"] else "") + ")"
        for q in _extra_questions(event_type)
    ]
    if questions:
        description += "; also ask: " + ", ".join(questions)
    return description

