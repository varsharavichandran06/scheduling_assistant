"""Live tests against the real cal.com API, to catch changes on cal.com's side.

Skipped unless CAL_API_KEY is set. The booking lifecycle test creates a real
booking (and sends emails), so it also needs CAL_LIVE_WRITE_TESTS=1.
"""

import os
from datetime import datetime, timedelta, timezone

import pytest
from dotenv import load_dotenv

from cal_client import CalApiError, CalClient

load_dotenv()

pytestmark = [
    pytest.mark.live,
    pytest.mark.skipif(not os.getenv("CAL_API_KEY"), reason="CAL_API_KEY not set"),
]


@pytest.fixture(scope="module")
def cal():
    return CalClient(os.environ["CAL_API_KEY"])


@pytest.fixture(scope="module")
def me(cal):
    return cal.get_me()


@pytest.fixture(scope="module")
def event_type(cal):
    event_types = cal.list_event_types()
    if not event_types:
        pytest.skip("account has no event types")
    return event_types[0]


def test_get_me(me):
    assert me["username"]
    assert me["timeZone"]


def test_list_event_types(event_type):
    assert {"id", "title", "lengthInMinutes"} <= event_type.keys()


def test_list_bookings(cal):
    bookings = cal.list_bookings()
    assert isinstance(bookings, list)
    for booking in bookings:
        assert {"uid", "title", "start", "end", "status", "attendees"} <= booking.keys()


def test_get_available_slots(cal, me, event_type):
    start = datetime.now(timezone.utc)
    slots = cal.get_available_slots(event_type["id"], start.isoformat(),
                                    (start + timedelta(days=7)).isoformat(), me["timeZone"])
    assert isinstance(slots, dict)
    for day_slots in slots.values():
        assert all("start" in slot for slot in day_slots)


def test_unknown_booking_raises_404(cal):
    with pytest.raises(CalApiError) as excinfo:
        cal.get_booking("does-not-exist")
    assert excinfo.value.status_code == 404


@pytest.mark.skipif(os.getenv("CAL_LIVE_WRITE_TESTS") != "1",
                    reason="set CAL_LIVE_WRITE_TESTS=1 to create real bookings")
def test_booking_lifecycle(cal, me, event_type):
    """Create, reschedule and cancel a booking in the next two open slots."""
    start = datetime.now(timezone.utc) + timedelta(days=1)
    slots = cal.get_available_slots(event_type["id"], start.isoformat(),
                                    (start + timedelta(days=7)).isoformat(), me["timeZone"])
    open_starts = [slot["start"] for day in sorted(slots) for slot in slots[day]]
    if len(open_starts) < 2:
        pytest.skip("need two open slots in the next week")

    booking = cal.create_booking(event_type["id"], open_starts[0], "Live Test", me["timeZone"],
                                 email=me["email"], notes="Automated live test")
    active_uid = booking["uid"]
    try:
        assert booking["status"] == "accepted"

        rescheduled = cal.reschedule_booking(active_uid, open_starts[1], reason="Automated live test")
        active_uid = rescheduled["uid"]
        assert rescheduled["uid"] != booking["uid"]
    finally:
        cancelled = cal.cancel_booking(active_uid, reason="Automated live test")

    assert cancelled["status"] == "cancelled"
