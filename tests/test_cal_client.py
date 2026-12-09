"""Unit tests for CalClient with the HTTP layer mocked out."""

from unittest.mock import MagicMock

import pytest

from cal_client import (
    BASE_URL,
    BOOKINGS_API_VERSION,
    EVENT_TYPES_API_VERSION,
    SLOTS_API_VERSION,
    CalApiError,
    CalClient,
)


def fake_response(status_code=200, body=None, text="", reason="OK"):
    response = MagicMock()
    response.ok = status_code < 400
    response.status_code = status_code
    response.text = text
    response.reason = reason
    if body is None:
        response.json.side_effect = ValueError("no JSON body")
    else:
        response.json.return_value = body
    return response


@pytest.fixture
def client():
    cal = CalClient("test-key")
    cal._session.request = MagicMock(return_value=fake_response(body={"data": "ok"}))
    return cal


def sent_request(client):
    """Return (method, url, kwargs) of the single request the client made."""
    client._session.request.assert_called_once()
    args, kwargs = client._session.request.call_args
    return args[0], args[1], kwargs


def test_sends_api_key_as_bearer_token():
    assert CalClient("test-key")._session.headers["Authorization"] == "Bearer test-key"


def test_returns_data_field_of_response(client):
    assert client.get_me() == "ok"


def test_passes_timeout(client):
    client.get_me()
    _, _, kwargs = sent_request(client)
    assert kwargs["timeout"] == 10


def test_get_me_sends_no_version_header(client):
    client.get_me()
    method, url, kwargs = sent_request(client)
    assert (method, url) == ("GET", f"{BASE_URL}/me")
    assert kwargs["headers"] == {}


def test_list_event_types(client):
    client.list_event_types()
    method, url, kwargs = sent_request(client)
    assert (method, url) == ("GET", f"{BASE_URL}/event-types")
    assert kwargs["headers"] == {"cal-api-version": EVENT_TYPES_API_VERSION}


def test_get_available_slots(client):
    client.get_available_slots(42, "2026-12-09T00:00:00-08:00", "2026-12-10T00:00:00-08:00",
                               "America/Los_Angeles")
    method, url, kwargs = sent_request(client)
    assert (method, url) == ("GET", f"{BASE_URL}/slots")
    assert kwargs["headers"] == {"cal-api-version": SLOTS_API_VERSION}
    assert kwargs["params"] == {
        "eventTypeId": 42,
        "start": "2026-12-09T00:00:00-08:00",
        "end": "2026-12-10T00:00:00-08:00",
        "timeZone": "America/Los_Angeles",
        "bookingUidToReschedule": None,
    }


def test_get_available_slots_for_reschedule(client):
    client.get_available_slots(42, "2026-12-09T00:00:00-08:00", "2026-12-10T00:00:00-08:00",
                               "America/Los_Angeles", booking_uid_to_reschedule="abc123")
    _, _, kwargs = sent_request(client)
    assert kwargs["params"]["bookingUidToReschedule"] == "abc123"


def test_list_bookings_defaults_to_upcoming(client):
    client.list_bookings()
    method, url, kwargs = sent_request(client)
    assert (method, url) == ("GET", f"{BASE_URL}/bookings")
    assert kwargs["headers"] == {"cal-api-version": BOOKINGS_API_VERSION}
    assert kwargs["params"]["status"] == "upcoming"


def test_list_bookings_with_time_window(client):
    client.list_bookings(status="past", after_start="2026-12-01T00:00:00Z",
                         before_end="2026-12-02T00:00:00Z")
    _, _, kwargs = sent_request(client)
    assert kwargs["params"] == {
        "status": "past",
        "afterStart": "2026-12-01T00:00:00Z",
        "beforeEnd": "2026-12-02T00:00:00Z",
    }


def test_get_booking(client):
    client.get_booking("abc123")
    method, url, _ = sent_request(client)
    assert (method, url) == ("GET", f"{BASE_URL}/bookings/abc123")


def test_create_booking_with_email(client):
    client.create_booking(42, "2026-12-09T18:00:00Z", "Ada", "America/Los_Angeles",
                          email="ada@example.com")
    method, url, kwargs = sent_request(client)
    assert (method, url) == ("POST", f"{BASE_URL}/bookings")
    assert kwargs["headers"] == {"cal-api-version": BOOKINGS_API_VERSION}
    assert kwargs["json"] == {
        "eventTypeId": 42,
        "start": "2026-12-09T18:00:00Z",
        "attendee": {
            "name": "Ada",
            "timeZone": "America/Los_Angeles",
            "email": "ada@example.com",
        },
    }


def test_create_booking_with_phone_only(client):
    client.create_booking(42, "2026-12-09T18:00:00Z", "Ada", "America/Los_Angeles",
                          phone="+14155550123")
    _, _, kwargs = sent_request(client)
    assert kwargs["json"]["attendee"] == {
        "name": "Ada",
        "timeZone": "America/Los_Angeles",
        "phoneNumber": "+14155550123",
    }


def test_create_booking_with_notes(client):
    client.create_booking(42, "2026-12-09T18:00:00Z", "Ada", "America/Los_Angeles",
                          email="ada@example.com", notes="Intro call")
    _, _, kwargs = sent_request(client)
    assert kwargs["json"]["bookingFieldsResponses"] == {"notes": "Intro call"}


def test_create_booking_with_answers_to_extra_questions(client):
    client.create_booking(42, "2026-12-09T18:00:00Z", "Ada", "America/Los_Angeles",
                          email="ada@example.com", notes="Intro call", answers={"company": "Acme"})
    _, _, kwargs = sent_request(client)
    assert kwargs["json"]["bookingFieldsResponses"] == {"company": "Acme", "notes": "Intro call"}


def test_create_booking_ignores_empty_notes(client):
    client.create_booking(42, "2026-12-09T18:00:00Z", "Ada", "America/Los_Angeles",
                          email="ada@example.com", notes="")
    _, _, kwargs = sent_request(client)
    assert "bookingFieldsResponses" not in kwargs["json"]


def test_cancel_booking_without_reason(client):
    client.cancel_booking("abc123")
    method, url, kwargs = sent_request(client)
    assert (method, url) == ("POST", f"{BASE_URL}/bookings/abc123/cancel")
    assert kwargs["json"] == {}


def test_cancel_booking_with_reason(client):
    client.cancel_booking("abc123", reason="Conflict")
    _, _, kwargs = sent_request(client)
    assert kwargs["json"] == {"cancellationReason": "Conflict"}


def test_reschedule_booking_without_reason(client):
    client.reschedule_booking("abc123", "2026-12-10T18:00:00Z")
    method, url, kwargs = sent_request(client)
    assert (method, url) == ("POST", f"{BASE_URL}/bookings/abc123/reschedule")
    assert kwargs["json"] == {"start": "2026-12-10T18:00:00Z"}


def test_reschedule_booking_with_reason(client):
    client.reschedule_booking("abc123", "2026-12-10T18:00:00Z", reason="Running late")
    _, _, kwargs = sent_request(client)
    assert kwargs["json"] == {"start": "2026-12-10T18:00:00Z", "reschedulingReason": "Running late"}


def test_error_uses_message_from_json_body(client):
    client._session.request.return_value = fake_response(
        404, body={"status": "error", "error": {"message": "Booking not found"}}
    )
    with pytest.raises(CalApiError) as excinfo:
        client.get_booking("missing")
    assert excinfo.value.status_code == 404
    assert excinfo.value.message == "Booking not found"


def test_error_falls_back_to_text_for_non_json_body(client):
    client._session.request.return_value = fake_response(502, text="Bad Gateway")
    with pytest.raises(CalApiError) as excinfo:
        client.get_me()
    assert excinfo.value.message == "Bad Gateway"


def test_error_falls_back_to_text_for_unexpected_json_shape(client):
    client._session.request.return_value = fake_response(400, body={"detail": "bad"}, text='{"detail": "bad"}')
    with pytest.raises(CalApiError) as excinfo:
        client.get_me()
    assert excinfo.value.message == '{"detail": "bad"}'


def test_error_falls_back_to_reason_for_empty_body(client):
    client._session.request.return_value = fake_response(500, reason="Internal Server Error")
    with pytest.raises(CalApiError) as excinfo:
        client.get_me()
    assert excinfo.value.message == "Internal Server Error"
