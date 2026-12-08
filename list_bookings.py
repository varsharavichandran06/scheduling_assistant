"""Fetch and print upcoming bookings from cal.com (API v2)."""

import os

import requests
from dotenv import load_dotenv

load_dotenv()

BASE_URL = "https://api.cal.com/v2"
HEADERS = {
    "Authorization": f"Bearer {os.environ['CAL_API_KEY']}",
    "cal-api-version": "2024-08-13",
}


def list_upcoming_bookings():
    response = requests.get(
        f"{BASE_URL}/bookings",
        headers=HEADERS,
        params={"status": "upcoming"},
        timeout=10,
    )
    response.raise_for_status()
    return response.json()["data"]


if __name__ == "__main__":
    bookings = list_upcoming_bookings()
    if not bookings:
        print("No upcoming bookings.")
    for booking in bookings:
        attendees = ", ".join(a["name"] for a in booking.get("attendees", []))
        print(f"{booking['start']}  {booking['title']}  ({attendees})  uid={booking['uid']}")
