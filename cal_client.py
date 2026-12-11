"""Thin client for the cal.com API v2 endpoints the assistant needs."""

import requests

BASE_URL = "https://api.cal.com/v2"

# cal.com versions each endpoint group separately through the cal-api-version header.
BOOKINGS_API_VERSION = "2024-08-13"
EVENT_TYPES_API_VERSION = "2024-06-14"
SLOTS_API_VERSION = "2024-09-04"
SCHEDULES_API_VERSION = "2024-06-11"


class CalApiError(Exception):
    """Raised when cal.com responds with an error."""

    def __init__(self, status_code, message):
        super().__init__(f"cal.com API error {status_code}: {message}")
        self.status_code = status_code
        self.message = message


class CalClient:
    """One method per cal.com action; each returns the response's data."""
    def __init__(self, api_key, timeout=10):
        self._session = requests.Session()
        self._session.headers["Authorization"] = f"Bearer {api_key}"
        self._timeout = timeout

    def get_me(self):
        """Return the account profile, including username and timeZone."""
        return self._request("GET", "/me")

    def list_event_types(self):
        """Return the user's event types (the templates bookings are made from)."""
        return self._request("GET", "/event-types", EVENT_TYPES_API_VERSION)

    def get_schedules(self):
        """Return the user's working-hours schedules."""
        return self._request("GET", "/schedules", SCHEDULES_API_VERSION)

    def get_available_slots(self, event_type_id, start, end, time_zone,
                            booking_uid_to_reschedule=None):
        """Return open slots as {"YYYY-MM-DD": [{"start": iso_datetime}, ...]}.

        start and end are ISO dates or datetimes; returned times are in time_zone. Pass
        booking_uid_to_reschedule to treat that booking's current time as free.
        """
        params = {
            "eventTypeId": event_type_id,
            "start": start,
            "end": end,
            "timeZone": time_zone,
            "bookingUidToReschedule": booking_uid_to_reschedule,
        }
        return self._request("GET", "/slots", SLOTS_API_VERSION, params=params)

    def list_bookings(self, status="upcoming", after_start=None, before_end=None):
        """Return bookings filtered by status and an optional time window."""
        params = {"status": status, "afterStart": after_start, "beforeEnd": before_end}
        return self._request("GET", "/bookings", BOOKINGS_API_VERSION, params=params)

    def get_booking(self, uid):
        """Return a single booking."""
        return self._request("GET", f"/bookings/{uid}", BOOKINGS_API_VERSION)

    def create_booking(self, event_type_id, start, attendee_name, attendee_time_zone,
                       email=None, phone=None, notes=None, answers=None):
        """Book event_type_id at start (ISO datetime) with a single attendee.

        cal.com needs at least one of email or phone; which is required depends on the
        event type's booking form. answers maps extra form field keys to the attendee's replies.
        """
        attendee = {"name": attendee_name, "timeZone": attendee_time_zone}
        if email:
            attendee["email"] = email
        if phone:
            attendee["phoneNumber"] = phone
        body = {"eventTypeId": event_type_id, "start": start, "attendee": attendee}
        responses = dict(answers or {})
        if notes:
            responses["notes"] = notes
        if responses:
            body["bookingFieldsResponses"] = responses
        return self._request("POST", "/bookings", BOOKINGS_API_VERSION, json=body)

    def cancel_booking(self, uid, reason=None):
        """Cancel a booking. Some accounts require a reason."""
        body = {"cancellationReason": reason} if reason else {}
        return self._request("POST", f"/bookings/{uid}/cancel", BOOKINGS_API_VERSION, json=body)

    def reschedule_booking(self, uid, new_start, reason=None):
        """Move a booking to new_start. cal.com returns a new booking with a new uid."""
        body = {"start": new_start}
        if reason:
            body["reschedulingReason"] = reason
        return self._request("POST", f"/bookings/{uid}/reschedule", BOOKINGS_API_VERSION, json=body)

    def _request(self, method, path, api_version=None, **kwargs):
        """Send a request and return its data, raising CalApiError on failure."""
        headers = {"cal-api-version": api_version} if api_version else {}
        response = self._session.request(
            method, f"{BASE_URL}{path}", headers=headers, timeout=self._timeout, **kwargs
        )
        if not response.ok:
            raise CalApiError(response.status_code, _error_message(response))
        return response.json()["data"]


def _error_message(response):
    """Pull the human-readable message out of a cal.com error body."""
    try:
        return response.json()["error"]["message"]
    except (ValueError, KeyError, TypeError):
        return response.text or response.reason
