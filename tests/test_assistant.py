"""Unit tests for SchedulingAssistant with OpenAI and cal.com mocked out."""

import json
from datetime import datetime
from unittest.mock import MagicMock

import pytest
import requests
from openai.types.chat import ChatCompletionMessage
from openai.types.chat import ChatCompletionMessageFunctionToolCall as ToolCall

from assistant import MAX_TOOL_ROUNDS, SchedulingAssistant, _contact_requirements
from cal_client import CalApiError

TIME_ZONE = "America/Los_Angeles"
EVENT_TYPE_30 = {"id": 30, "title": "30 min meeting", "lengthInMinutes": 30}  # default form

# Event types whose booking forms ask for different contact details.
EVENT_TYPE_PHONE = {
    "id": 45, "title": "Phone screen", "lengthInMinutes": 45,
    "bookingFields": [
        {"slug": "email", "required": False},
        {"slug": "attendeePhoneNumber", "required": True},
    ],
}
EVENT_TYPE_EITHER = {
    "id": 60, "title": "Coffee chat", "lengthInMinutes": 60,
    "bookingFields": [{"slug": "email", "required": False}],
}

# Open slots on Thu Dec 10, 2026, as cal.com would return them (Pacific time is UTC-8).
OPEN_SLOTS = {
    "2026-12-10": [
        {"start": "2026-12-10T12:00:00.000-08:00"},
        {"start": "2026-12-10T12:30:00.000-08:00"},
        {"start": "2026-12-10T13:00:00.000-08:00"},
    ]
}

def fixed_clock(tz):
    return datetime(2026, 12, 7, 9, 0, tzinfo=tz)  # a Monday


def make_booking(**overrides):
    """A booking on Thu Dec 10, 12:00-12:30 PM Pacific (UTC-8)."""
    booking = {
        "uid": "abc123",
        "title": "30 min meeting between Founder and Ada",
        "status": "accepted",
        "start": "2026-12-10T20:00:00.000Z",
        "end": "2026-12-10T20:30:00.000Z",
        "eventTypeId": 30,
        "attendees": [{"name": "Ada", "email": "ada@example.com", "timeZone": TIME_ZONE}],
        "description": "Intro chat",
    }
    return {**booking, **overrides}


def reply(content=None, tool_calls=None):
    """Build a fake chat completion response holding one assistant message."""
    message = ChatCompletionMessage(role="assistant", content=content, tool_calls=tool_calls)
    return MagicMock(choices=[MagicMock(message=message)])


def tool_call(name, arguments, call_id="call_1"):
    return ToolCall(id=call_id, type="function",
                    function={"name": name, "arguments": json.dumps(arguments)})


@pytest.fixture
def cal():
    cal = MagicMock()
    cal.get_me.return_value = {"name": "Founder", "timeZone": TIME_ZONE}
    cal.list_event_types.return_value = [EVENT_TYPE_30, EVENT_TYPE_PHONE, EVENT_TYPE_EITHER]
    cal.list_bookings.return_value = []
    cal.get_available_slots.return_value = OPEN_SLOTS
    return cal


@pytest.fixture
def llm():
    return MagicMock()


@pytest.fixture
def assistant(cal, llm):
    return SchedulingAssistant(cal, openai_client=llm, clock=fixed_clock)


def run_tool(assistant, name, **arguments):
    return assistant._run_tool(name, json.dumps(arguments))


# System prompt


def test_system_prompt_includes_date_weekdays_and_time_zone(assistant):
    prompt = assistant._system_prompt()
    assert "Monday, December 07, 2026, 09:00 AM (America/Los_Angeles)" in prompt
    assert "- Monday 2026-12-07 (today)" in prompt
    assert "- Thursday 2026-12-10\n" in prompt
    assert "- Sunday 2026-12-20" in prompt  # 14 days ahead, inclusive of today


def test_system_prompt_lists_event_types(assistant):
    assert "- id 30: 30 min meeting (30 min)" in assistant._system_prompt()


def test_system_prompt_without_event_types(cal, llm):
    cal.list_event_types.return_value = []
    assistant = SchedulingAssistant(cal, openai_client=llm, clock=fixed_clock)
    assert "none (the user must create one in cal.com before booking)" in assistant._system_prompt()


def test_system_prompt_is_refreshed_on_every_message(cal, llm):
    now = {"value": datetime(2026, 12, 7, 23, 59)}
    assistant = SchedulingAssistant(cal, openai_client=llm,
                                    clock=lambda tz: now["value"].replace(tzinfo=tz))
    llm.chat.completions.create.return_value = reply("Hi")

    assistant.send("hello")
    now["value"] = datetime(2026, 12, 8, 0, 1)
    assistant.send("hello again")

    system_prompt = llm.chat.completions.create.call_args.kwargs["messages"][0]["content"]
    assert "- Tuesday 2026-12-08 (today)" in system_prompt


# Conversation loop


def test_send_returns_plain_reply(assistant, llm):
    llm.chat.completions.create.return_value = reply("You're free all day.")
    assert assistant.send("what's on today?") == "You're free all day."


def test_send_runs_tool_and_returns_followup(assistant, cal, llm):
    cal.list_bookings.return_value = [make_booking()]
    llm.chat.completions.create.side_effect = [
        reply(tool_calls=[tool_call("list_bookings", {})]),
        reply("You have an intro with Ada on Thursday."),
    ]

    assert assistant.send("what's coming up?") == "You have an intro with Ada on Thursday."
    messages = llm.chat.completions.create.call_args.kwargs["messages"]
    tool_message = messages[-2]  # followed by the final assistant reply
    assert tool_message["role"] == "tool"
    assert tool_message["tool_call_id"] == "call_1"
    assert json.loads(tool_message["content"])["bookings"][0]["uid"] == "abc123"


def test_send_runs_every_tool_call_in_a_response(assistant, cal, llm):
    llm.chat.completions.create.side_effect = [
        reply(tool_calls=[
            tool_call("list_bookings", {"status": "upcoming"}, call_id="call_1"),
            tool_call("list_bookings", {"status": "past"}, call_id="call_2"),
        ]),
        reply("Done."),
    ]
    cal.list_bookings.return_value = []

    assistant.send("show me everything")

    assert cal.list_bookings.call_count == 2
    messages = llm.chat.completions.create.call_args.kwargs["messages"]
    assert [m["tool_call_id"] for m in messages if m["role"] == "tool"] == ["call_1", "call_2"]


def test_send_keeps_history_across_messages(assistant, llm):
    llm.chat.completions.create.return_value = reply("Sure.")
    assistant.send("first")
    assistant.send("second")

    messages = llm.chat.completions.create.call_args.kwargs["messages"]
    assert [m["role"] for m in messages] == ["system", "user", "assistant", "user", "assistant"]


def test_send_gives_up_after_max_tool_rounds(assistant, cal, llm):
    cal.list_bookings.return_value = []
    llm.chat.completions.create.return_value = reply(tool_calls=[tool_call("list_bookings", {})])

    assert "rephrase" in assistant.send("loop forever")
    assert llm.chat.completions.create.call_count == MAX_TOOL_ROUNDS


# Tool dispatch and error handling


def test_unknown_tool_returns_error(assistant):
    assert assistant._run_tool("delete_everything", "{}") == {"error": "Unknown tool: delete_everything"}


def test_malformed_json_arguments_return_error(assistant):
    assert assistant._run_tool("list_bookings", "{not json")["error"].startswith("Invalid arguments")


def test_missing_required_argument_returns_error(assistant):
    assert run_tool(assistant, "cancel_booking")["error"].startswith("Invalid arguments")


def test_unexpected_argument_returns_error(assistant):
    assert run_tool(assistant, "list_bookings", color="blue")["error"].startswith("Invalid arguments")


def test_invalid_datetime_returns_error(assistant):
    result = run_tool(assistant, "find_available_slots", event_type_id=30,
                      start="next thursday", end="2026-12-11T00:00:00-08:00")
    assert result["error"].startswith("Invalid arguments")


def test_cal_api_error_returns_its_message(assistant, cal):
    cal.cancel_booking.side_effect = CalApiError(404, "Booking not found")
    assert run_tool(assistant, "cancel_booking", uid="missing") == {"error": "Booking not found"}


def test_network_failure_returns_friendly_error(assistant, cal):
    cal.list_bookings.side_effect = requests.ConnectionError()
    assert "Couldn't reach cal.com" in run_tool(assistant, "list_bookings")["error"]


# list_bookings


def test_list_bookings_summarizes_in_local_time(assistant, cal):
    cal.list_bookings.return_value = [make_booking()]
    result = run_tool(assistant, "list_bookings")

    cal.list_bookings.assert_called_once_with("upcoming", None, None)
    assert result == {"bookings": [{
        "uid": "abc123",
        "title": "30 min meeting between Founder and Ada",
        "status": "accepted",
        "start": "2026-12-10T12:00:00-08:00",
        "end": "2026-12-10T12:30:00-08:00",
        "event_type_id": 30,
        "attendees": [{"name": "Ada", "email": "ada@example.com"}],
        "notes": "Intro chat",
    }]}


def test_list_bookings_passes_filters(assistant, cal):
    cal.list_bookings.return_value = []
    run_tool(assistant, "list_bookings", status="cancelled",
             after_start="2026-12-08T00:00:00-08:00", before_end="2026-12-09T00:00:00-08:00")
    cal.list_bookings.assert_called_once_with(
        "cancelled", "2026-12-08T00:00:00-08:00", "2026-12-09T00:00:00-08:00"
    )


def test_list_bookings_empty_notes_become_none(assistant, cal):
    cal.list_bookings.return_value = [make_booking(description="")]
    assert run_tool(assistant, "list_bookings")["bookings"][0]["notes"] is None


def test_list_bookings_handles_missing_attendees(assistant, cal):
    booking = make_booking()
    del booking["attendees"]
    cal.list_bookings.return_value = [booking]
    assert run_tool(assistant, "list_bookings")["bookings"][0]["attendees"] == []


# find_available_slots


def test_find_available_slots_flattens_days_in_order(assistant, cal):
    cal.get_available_slots.return_value = {
        "2026-12-11": [{"start": "2026-12-11T09:00:00.000-08:00"}],
        "2026-12-10": [{"start": "2026-12-10T16:00:00.000-08:00"}],
    }
    result = run_tool(assistant, "find_available_slots", event_type_id=30,
                      start="2026-12-10T00:00:00-08:00", end="2026-12-12T00:00:00-08:00")
    assert result == {"slots": ["2026-12-10T16:00:00.000-08:00", "2026-12-11T09:00:00.000-08:00"]}


def test_find_available_slots_treats_naive_times_as_local(assistant, cal):
    run_tool(assistant, "find_available_slots", event_type_id=30,
             start="2026-12-10T12:00:00", end="2026-12-10T17:00:00")
    cal.get_available_slots.assert_called_once_with(
        30, "2026-12-10T12:00:00-08:00", "2026-12-10T17:00:00-08:00", TIME_ZONE
    )




# create_booking


OUTSIDE_HOURS = ("That time is outside the available hours set in cal.com, or blocked on a "
                 "connected calendar.")


def book(assistant, start, event_type_id=30):
    return run_tool(assistant, "create_booking", event_type_id=event_type_id, start=start,
                    attendee_name="Ada", attendee_email="ada@example.com")


def test_create_booking_in_open_slot(assistant, cal):
    cal.create_booking.return_value = make_booking()
    result = run_tool(assistant, "create_booking", event_type_id=30,
                      start="2026-12-10T12:00:00-08:00", attendee_name="Ada",
                      attendee_email="ada@example.com", notes="Intro chat")

    cal.create_booking.assert_called_once_with(
        30, "2026-12-10T12:00:00-08:00", "Ada", TIME_ZONE,
        email="ada@example.com", phone=None, notes="Intro chat",
    )
    assert result["booked"]["uid"] == "abc123"


def test_create_booking_checks_slots_for_the_whole_local_day(assistant, cal):
    cal.create_booking.return_value = make_booking()
    book(assistant, "2026-12-10T12:00:00-08:00")
    cal.get_available_slots.assert_called_once_with(
        30, "2026-12-10T00:00:00-08:00", "2026-12-11T00:00:00-08:00", TIME_ZONE, None
    )


def test_create_booking_outside_available_hours(assistant, cal):
    assert book(assistant, "2026-12-10T19:00:00-08:00") == {"error": OUTSIDE_HOURS}
    cal.create_booking.assert_not_called()


def test_create_booking_off_slot_time_is_rejected(assistant, cal):
    # cal.com itself accepts an odd time like 12:07 within working hours.
    assert book(assistant, "2026-12-10T12:07:00-08:00") == {"error": OUTSIDE_HOURS}
    cal.create_booking.assert_not_called()


def test_create_booking_names_the_clashing_meeting(assistant, cal):
    cal.get_available_slots.return_value = {}
    cal.list_bookings.return_value = [make_booking()]  # 12:00-12:30
    assert book(assistant, "2026-12-10T12:15:00-08:00") == {
        "error": 'That clashes with "30 min meeting between Founder and Ada" at Thu, Dec 10, 12:00 PM.'
    }
    cal.create_booking.assert_not_called()


def test_create_booking_clash_check_looks_around_the_meeting(assistant, cal):
    cal.get_available_slots.return_value = {}
    book(assistant, "2026-12-10T12:15:00-08:00")
    cal.list_bookings.assert_called_once_with(
        "upcoming", "2026-12-09T12:15:00-08:00", "2026-12-11T12:45:00-08:00"
    )


def test_create_booking_back_to_back_is_not_a_clash(assistant, cal):
    cal.get_available_slots.return_value = {}
    cal.list_bookings.return_value = [make_booking()]  # ends 12:30
    assert book(assistant, "2026-12-10T12:30:00-08:00") == {"error": OUTSIDE_HOURS}


def test_create_booking_rejects_past_time(assistant, cal):
    assert book(assistant, "2026-12-07T08:00:00-08:00") == {"error": "That time is in the past."}
    cal.get_available_slots.assert_not_called()
    cal.create_booking.assert_not_called()


def test_create_booking_rejects_unknown_event_type(assistant, cal):
    assert book(assistant, "2026-12-10T12:00:00-08:00", event_type_id=999) == {
        "error": "Unknown event type id 999."
    }
    cal.get_available_slots.assert_not_called()
    cal.create_booking.assert_not_called()


def test_create_booking_treats_naive_time_as_local(assistant, cal):
    cal.create_booking.return_value = make_booking()
    assert "booked" in book(assistant, "2026-12-10T12:00:00")
    assert cal.create_booking.call_args.args[1] == "2026-12-10T12:00:00-08:00"


def test_create_booking_accepts_same_instant_in_utc(assistant, cal):
    cal.create_booking.return_value = make_booking()
    assert "booked" in book(assistant, "2026-12-10T20:00:00Z")


# check_time


def test_check_time_open_slot(assistant):
    result = run_tool(assistant, "check_time", event_type_id=30, start="2026-12-10T12:30:00-08:00")
    assert result == {"bookable": True}


def test_check_time_gives_reason(assistant):
    result = run_tool(assistant, "check_time", event_type_id=30, start="2026-12-11T17:00:00-08:00")
    assert result == {"bookable": False, "reason": OUTSIDE_HOURS}


def test_check_time_for_reschedule_frees_the_booking_being_moved(assistant, cal):
    run_tool(assistant, "check_time", event_type_id=30, start="2026-12-10T12:30:00-08:00",
             reschedule_uid="abc123")
    assert cal.get_available_slots.call_args.args[4] == "abc123"


def test_check_time_unknown_event_type(assistant):
    result = run_tool(assistant, "check_time", event_type_id=999, start="2026-12-10T12:00:00-08:00")
    assert result == {"error": "Unknown event type id 999."}


# Attendee contact details, which each event type's booking form decides


def test_system_prompt_lists_contact_needs_per_event_type(assistant):
    prompt = assistant._system_prompt()
    assert "- id 30: 30 min meeting (30 min); attendee needs email" in prompt
    assert "- id 45: Phone screen (45 min); attendee needs phone number" in prompt
    assert "- id 60: Coffee chat (60 min); attendee needs an email or phone number" in prompt


def test_contact_requirements_from_booking_form():
    assert _contact_requirements(EVENT_TYPE_30) == {"email": True, "phone": False}
    assert _contact_requirements(EVENT_TYPE_PHONE) == {"email": False, "phone": True}
    assert _contact_requirements(EVENT_TYPE_EITHER) == {"email": False, "phone": False}


def test_hidden_fields_are_not_required():
    event_type = {"bookingFields": [{"slug": "email", "required": True, "hidden": True},
                                    {"slug": "attendeePhoneNumber", "required": True}]}
    assert _contact_requirements(event_type) == {"email": False, "phone": True}


def test_create_booking_requires_email_when_form_does(assistant, cal):
    result = run_tool(assistant, "create_booking", event_type_id=30,
                      start="2026-12-10T12:00:00-08:00", attendee_name="Ada",
                      attendee_phone="+14155550123")
    assert result == {"error": "This event type needs the attendee's email."}
    cal.get_available_slots.assert_not_called()
    cal.create_booking.assert_not_called()


def test_create_booking_requires_phone_when_form_does(assistant, cal):
    result = run_tool(assistant, "create_booking", event_type_id=45,
                      start="2026-12-10T12:00:00-08:00", attendee_name="Ada",
                      attendee_email="ada@example.com")
    assert result == {"error": "This event type needs the attendee's phone number."}
    cal.create_booking.assert_not_called()


def test_create_booking_with_phone_only_when_email_is_optional(assistant, cal):
    cal.create_booking.return_value = make_booking()
    result = run_tool(assistant, "create_booking", event_type_id=60,
                      start="2026-12-10T12:00:00-08:00", attendee_name="Ada",
                      attendee_phone="+14155550123")
    assert "booked" in result
    assert cal.create_booking.call_args.kwargs == {
        "email": None, "phone": "+14155550123", "notes": None
    }


def test_create_booking_needs_some_contact_even_when_both_are_optional(assistant, cal):
    result = run_tool(assistant, "create_booking", event_type_id=60,
                      start="2026-12-10T12:00:00-08:00", attendee_name="Ada")
    assert result == {"error": "cal.com needs an email or phone number for the attendee."}
    cal.create_booking.assert_not_called()


# cancel_booking


def test_cancel_booking_passes_reason(assistant, cal):
    cal.cancel_booking.return_value = make_booking(status="cancelled")
    result = run_tool(assistant, "cancel_booking", uid="abc123", reason="Candidate withdrew")

    cal.cancel_booking.assert_called_once_with("abc123", "Candidate withdrew")
    assert result["cancelled"]["status"] == "cancelled"


# reschedule_booking


OTHER_BOOKING = make_booking(uid="other", title="Board prep",
                             start="2026-12-10T22:00:00.000Z", end="2026-12-10T23:00:00.000Z")


def reschedule(assistant, new_start):
    return run_tool(assistant, "reschedule_booking", uid="abc123", new_start=new_start)


def test_reschedule_booking_to_open_slot(assistant, cal):
    cal.get_booking.return_value = make_booking()
    cal.reschedule_booking.return_value = make_booking(uid="new456",
                                                       start="2026-12-10T21:00:00.000Z",
                                                       end="2026-12-10T21:30:00.000Z")
    result = run_tool(assistant, "reschedule_booking", uid="abc123",
                      new_start="2026-12-10T13:00:00-08:00", reason="Running late")

    cal.get_available_slots.assert_called_once_with(
        30, "2026-12-10T00:00:00-08:00", "2026-12-11T00:00:00-08:00", TIME_ZONE, "abc123"
    )
    cal.reschedule_booking.assert_called_once_with("abc123", "2026-12-10T13:00:00-08:00",
                                                   "Running late")
    assert result["rescheduled"]["uid"] == "new456"
    assert result["rescheduled"]["start"] == "2026-12-10T13:00:00-08:00"


def test_reschedule_rejects_time_outside_available_hours(assistant, cal):
    cal.get_booking.return_value = make_booking()
    assert reschedule(assistant, "2026-12-10T19:00:00-08:00") == {"error": OUTSIDE_HOURS}
    cal.reschedule_booking.assert_not_called()


def test_reschedule_does_not_clash_with_itself(assistant, cal):
    cal.get_booking.return_value = make_booking()
    cal.get_available_slots.return_value = {}
    cal.list_bookings.return_value = [make_booking()]
    assert reschedule(assistant, "2026-12-10T12:15:00-08:00") == {"error": OUTSIDE_HOURS}


def test_reschedule_names_clash_using_the_meetings_own_length(assistant, cal):
    # A one-hour meeting moved to 1:30 PM would run into Board prep at 2 PM.
    cal.get_booking.return_value = make_booking(end="2026-12-10T21:00:00.000Z")
    cal.get_available_slots.return_value = {}
    cal.list_bookings.return_value = [OTHER_BOOKING]
    assert reschedule(assistant, "2026-12-10T13:30:00-08:00") == {
        "error": 'That clashes with "Board prep" at Thu, Dec 10, 2:00 PM.'
    }


def test_reschedule_rejects_past_time(assistant, cal):
    cal.get_booking.return_value = make_booking()
    assert reschedule(assistant, "2026-12-06T10:00:00-08:00") == {"error": "That time is in the past."}
    cal.reschedule_booking.assert_not_called()


def test_reschedule_unknown_booking_returns_error(assistant, cal):
    cal.get_booking.side_effect = CalApiError(404, "Booking with uid=nope was not found")
    result = run_tool(assistant, "reschedule_booking", uid="nope",
                      new_start="2026-12-10T12:00:00-08:00")
    assert result == {"error": "Booking with uid=nope was not found"}
    cal.reschedule_booking.assert_not_called()
