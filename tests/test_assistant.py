"""Unit tests for SchedulingAssistant with OpenAI and cal.com mocked out."""

import json
from datetime import datetime
from unittest.mock import MagicMock

import pytest
import requests
from openai.types.chat import ChatCompletionMessage
from openai.types.chat import ChatCompletionMessageFunctionToolCall as ToolCall

from assistant import MAX_TOOL_ROUNDS, SchedulingAssistant, _contact_requirements, _extra_questions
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
EVENT_TYPE_QUESTIONS = {
    "id": 75, "title": "Founder intro", "lengthInMinutes": 30,
    "bookingFields": [
        {"slug": "name", "required": True},
        {"slug": "email", "required": True},
        {"slug": "location", "required": True},  # standard field: not an extra question
        {"slug": "company", "label": "Company", "required": True},
        {"slug": "stage", "label": "Stage", "required": True,
         "options": [{"label": "Seed", "value": "seed"}, {"label": "Series A", "value": "series-a"}]},
        {"slug": "referrer", "label": "Referrer", "required": False},
        {"slug": "internal", "label": "Internal", "required": True, "hidden": True},
    ],
}

# Open slots on Thu Dec 10, 2026, as cal.com would return them (Pacific time is UTC-8).
OPEN_SLOTS = {
    "2026-12-10": [
        {"start": "2026-12-10T12:00:00.000-08:00"},
        {"start": "2026-12-10T12:30:00.000-08:00"},
        {"start": "2026-12-10T13:00:00.000-08:00"},
    ]
}

SCHEDULE = {
    "id": 1, "isDefault": True, "timeZone": TIME_ZONE, "overrides": [],
    "availability": [{"days": ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday"],
                      "startTime": "09:00", "endTime": "17:00"}],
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
    cal.list_event_types.return_value = [
        EVENT_TYPE_30, EVENT_TYPE_PHONE, EVENT_TYPE_EITHER, EVENT_TYPE_QUESTIONS
    ]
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


def test_list_bookings_treats_filters_without_offset_as_local_time(assistant, cal):
    cal.list_bookings.return_value = []
    run_tool(assistant, "list_bookings", after_start="2026-12-09T00:00:00",
             before_end="2026-12-09T23:59:59")
    cal.list_bookings.assert_called_once_with(
        "upcoming", "2026-12-09T00:00:00-08:00", "2026-12-09T23:59:59-08:00"
    )


def test_list_bookings_with_an_invalid_filter_returns_error(assistant):
    assert run_tool(assistant, "list_bookings", after_start="wednesday")["error"].startswith(
        "Invalid arguments"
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


@pytest.mark.parametrize("requested, reason", [
    ("2026-12-10T08:00:00", "outside working hours"),  # before 9
    ("2026-12-10T16:45:00", "outside working hours"),  # would end after 5
    ("2026-12-12T11:00:00", "outside working hours"),  # Saturday
    ("2026-12-10T12:15:00", "already booked"),  # overlaps the 12:00 booking
    ("2026-12-10T14:10:00", "not a listed slot"),
])
def test_find_available_slots_explains_an_unavailable_time(assistant, cal, requested, reason):
    cal.get_available_slots.return_value = OPEN_SLOTS
    cal.get_schedules.return_value = [SCHEDULE]
    cal.list_bookings.return_value = [make_booking()]
    result = run_tool(assistant, "find_available_slots", event_type_id=30,
                      start="2026-12-10T00:00:00", end="2026-12-10T23:59:00",
                      requested_time=requested)
    assert result["unavailable_reason"] == reason


def test_find_available_slots_gives_no_reason_for_a_listed_time(assistant, cal):
    cal.get_available_slots.return_value = OPEN_SLOTS
    result = run_tool(assistant, "find_available_slots", event_type_id=30,
                      start="2026-12-10T00:00:00", end="2026-12-10T23:59:00",
                      requested_time="2026-12-10T12:30:00")
    assert "unavailable_reason" not in result


def test_find_available_slots_treats_naive_times_as_local(assistant, cal):
    run_tool(assistant, "find_available_slots", event_type_id=30,
             start="2026-12-10T12:00:00", end="2026-12-10T17:00:00")
    cal.get_available_slots.assert_called_once_with(
        30, "2026-12-10T12:00:00-08:00", "2026-12-10T17:00:00-08:00", TIME_ZONE, None
    )




# find_available_slots for a booking being moved


def test_find_available_slots_can_free_the_booking_being_moved(assistant, cal):
    run_tool(assistant, "find_available_slots", event_type_id=30, start="2026-12-10T09:00:00-08:00",
             end="2026-12-10T17:00:00-08:00", reschedule_uid="abc123")
    assert cal.get_available_slots.call_args.args[4] == "abc123"


# create_booking: cal.com validates times, so the assistant just passes them through


def book(assistant, start, event_type_id=30, **extra):
    return run_tool(assistant, "create_booking", event_type_id=event_type_id, start=start,
                    attendee_name="Ada", attendee_email="ada@example.com", **extra)


def test_create_booking_sends_details_to_cal_com(assistant, cal):
    cal.create_booking.return_value = make_booking()
    result = book(assistant, "2026-12-10T12:00:00-08:00", notes="Intro chat")

    cal.create_booking.assert_called_once_with(
        30, "2026-12-10T12:00:00-08:00", "Ada", TIME_ZONE,
        email="ada@example.com", phone=None, notes="Intro chat", answers=None,
    )
    assert result["booked"]["uid"] == "abc123"


def test_create_booking_does_not_second_guess_the_time(assistant, cal):
    # A 45-minute event only lists slots every 45 minutes, so 2:00 PM isn't listed, but
    # cal.com books it. Validation is left to cal.com.
    cal.create_booking.return_value = make_booking()
    result = run_tool(assistant, "create_booking", event_type_id=45,
                      start="2026-12-10T14:00:00-08:00", attendee_name="Ada",
                      attendee_phone="+14155550123")
    assert "booked" in result
    cal.get_available_slots.assert_not_called()
    cal.list_bookings.assert_not_called()


@pytest.mark.parametrize("message", [
    "User either already has booking at this time or is not available",
    "Attempting to book a meeting in the past.",
])
def test_create_booking_passes_cal_com_refusal_to_the_model(assistant, cal, message):
    cal.create_booking.side_effect = CalApiError(409, message)
    assert book(assistant, "2026-12-10T19:00:00-08:00") == {"error": message}



def test_create_booking_treats_naive_time_as_local(assistant, cal):
    cal.create_booking.return_value = make_booking()
    assert "booked" in book(assistant, "2026-12-10T12:00:00")
    assert cal.create_booking.call_args.args[1] == "2026-12-10T12:00:00-08:00"


# What each event type's booking form requires: read from the API, never assumed


def test_system_prompt_lists_what_each_event_type_needs(assistant):
    prompt = assistant._system_prompt()
    assert "- id 30: 30 min meeting (30 min); attendee needs email\n" in prompt
    assert "- id 45: Phone screen (45 min); attendee needs phone number\n" in prompt
    assert "- id 60: Coffee chat (60 min); attendee needs an email or phone number\n" in prompt
    assert ("- id 75: Founder intro (30 min); attendee needs email; also ask: "
            "Company (key: company), Stage (key: stage, one of: seed, series-a)\n") in prompt


def test_contact_requirements_from_booking_form():
    assert _contact_requirements(EVENT_TYPE_30) == {"email": True, "phone": False}
    assert _contact_requirements(EVENT_TYPE_PHONE) == {"email": False, "phone": True}
    assert _contact_requirements(EVENT_TYPE_EITHER) == {"email": False, "phone": False}


def test_hidden_contact_fields_are_not_required():
    event_type = {"bookingFields": [{"slug": "email", "required": True, "hidden": True},
                                    {"slug": "attendeePhoneNumber", "required": True}]}
    assert _contact_requirements(event_type) == {"email": False, "phone": True}


def test_extra_questions_skip_standard_optional_and_hidden_fields():
    assert [q["key"] for q in _extra_questions(EVENT_TYPE_QUESTIONS)] == ["company", "stage"]


def test_extra_questions_for_default_form_is_empty():
    assert _extra_questions(EVENT_TYPE_30) == []




def test_create_booking_with_phone_only_when_email_is_optional(assistant, cal):
    cal.create_booking.return_value = make_booking()
    result = run_tool(assistant, "create_booking", event_type_id=60,
                      start="2026-12-10T12:00:00-08:00", attendee_name="Ada",
                      attendee_phone="+14155550123")
    assert "booked" in result
    assert cal.create_booking.call_args.kwargs == {
        "email": None, "phone": "+14155550123", "notes": None, "answers": None
    }





def test_create_booking_sends_answers_to_extra_questions(assistant, cal):
    cal.create_booking.return_value = make_booking()
    answers = {"company": "Acme", "stage": "seed"}
    assert "booked" in book(assistant, "2026-12-10T12:00:00-08:00", event_type_id=75,
                            answers=answers)
    assert cal.create_booking.call_args.kwargs["answers"] == answers


# cancel_booking


def test_cancel_booking_passes_reason(assistant, cal):
    cal.cancel_booking.return_value = make_booking(status="cancelled")
    result = run_tool(assistant, "cancel_booking", uid="abc123", reason="Candidate withdrew")

    cal.cancel_booking.assert_called_once_with("abc123", "Candidate withdrew")
    assert result["cancelled"]["status"] == "cancelled"


def test_cancel_unknown_booking_returns_error(assistant, cal):
    cal.cancel_booking.side_effect = CalApiError(404, "Booking not found")
    assert run_tool(assistant, "cancel_booking", uid="nope") == {"error": "Booking not found"}


# reschedule_booking


def test_reschedule_booking_sends_new_time_and_returns_new_booking(assistant, cal):
    cal.reschedule_booking.return_value = make_booking(uid="new456",
                                                       start="2026-12-10T21:00:00.000Z",
                                                       end="2026-12-10T21:30:00.000Z")
    result = run_tool(assistant, "reschedule_booking", uid="abc123",
                      new_start="2026-12-10T13:00:00-08:00", reason="Running late")

    cal.reschedule_booking.assert_called_once_with("abc123", "2026-12-10T13:00:00-08:00",
                                                   "Running late")
    assert result["rescheduled"]["uid"] == "new456"
    assert result["rescheduled"]["start"] == "2026-12-10T13:00:00-08:00"
    cal.get_available_slots.assert_not_called()


def test_reschedule_booking_treats_naive_time_as_local(assistant, cal):
    cal.reschedule_booking.return_value = make_booking(uid="new456")
    run_tool(assistant, "reschedule_booking", uid="abc123", new_start="2026-12-10T13:00:00")
    assert cal.reschedule_booking.call_args.args[1] == "2026-12-10T13:00:00-08:00"


def test_reschedule_passes_cal_com_refusal_to_the_model(assistant, cal):
    message = "User either already has booking at this time or is not available"
    cal.reschedule_booking.side_effect = CalApiError(409, message)
    result = run_tool(assistant, "reschedule_booking", uid="abc123",
                      new_start="2026-12-10T19:00:00-08:00")
    assert result == {"error": message}


def test_required_notes_field_is_listed_as_a_question():
    event_type = {"bookingFields": [{"slug": "email", "required": True},
                                    {"slug": "notes", "label": "What do you want to discuss?",
                                     "required": True}]}
    assert [q["key"] for q in _extra_questions(event_type)] == ["notes"]
