"""Streamlit chat UI for the scheduling assistant. Run with: streamlit run app.py"""

import calendar
import html
import os
from collections import defaultdict
from datetime import date, datetime

import openai
import requests
import streamlit as st
from dotenv import load_dotenv

from assistant import SchedulingAssistant
from cal_client import CalApiError, CalClient

EXAMPLE_PROMPTS = [
    "What's on my calendar?",
    "Book a 30-min meeting",
    "Move a meeting",
]

# How often the bookings sidebar and calendar re-fetch, to pick up changes made outside the chat.
REFRESH_INTERVAL = "30s"

# The chat and the upcoming list scroll inside their own boxes, so the page itself never scrolls
# and the title, calendar and input stay in view.
CHAT_HEIGHT = 480  # fallback; PAGE_CSS sizes the chat box from the window height
UPCOMING_HEIGHT = 480

PAGE_CSS = """
<style>
/* No page scroll: the layout fills the window and only the boxes inside it scroll. */
[data-testid="stMain"] { overflow: hidden; }
[data-testid="stMainBlockContainer"] { padding-top: 4.5rem; padding-bottom: 1rem; }
h1 { font-size: 1.9rem !important; white-space: nowrap; }

/* Suggestion buttons share one line, so keep their text from being cut off. */
.st-key-suggestions button { padding: 0.25rem 0.35rem; }
.st-key-suggestions button p { font-size: 0.8rem; white-space: nowrap; }

/* Chat area: as tall as the window allows, leaving room for the title, input and suggestions. */
.st-key-chat_box {
    flex: 0 0 auto !important;
    height: calc(100vh - CHAT_OFFSET) !important;
    min-height: 10rem;
}
/* Streamlit also reserves the original pixel height on the wrapper around the box. */
div:has(> .st-key-chat_box) { height: auto !important; flex: 0 0 auto !important; }

/* Messages sit at the bottom of the box until it fills, then it scrolls. */
.st-key-chat_box > :first-child { margin-top: auto; }

/* Calendar: keep the month grid compact so it fits short windows. */
.cal-grid .day { aspect-ratio: 1.25; }
</style>
"""

CALENDAR_CSS = """
<style>
.cal-grid { display: grid; grid-template-columns: repeat(7, 1fr); gap: 6px; }
.cal-grid .weekday { text-align: center; font-size: 0.8rem; font-weight: 600; opacity: 0.6; }
.cal-grid .day {
    aspect-ratio: 1.25; display: flex; align-items: center; justify-content: center;
    border-radius: 8px; font-size: 0.95rem;
}
.cal-grid .today { box-shadow: inset 0 0 0 2px #ff4b4b; }
.cal-grid .busy { background: #ff4b4b; color: white; font-weight: 600; cursor: help; }
.cal-grid .busy.today { box-shadow: inset 0 0 0 2px rgba(255, 255, 255, 0.8); }
</style>
"""

st.set_page_config(page_title="Scheduling Assistant", page_icon="📅", layout="wide")


def start_session():
    """Create the cal.com client and assistant once per browser session."""
    load_dotenv()
    missing = [key for key in ("CAL_API_KEY", "OPENAI_API_KEY") if not os.getenv(key)]
    if missing:
        st.error(f"Missing {', '.join(missing)}. Add them to a .env file (see .env.example) "
                 "and restart the app.")
        st.stop()
    try:
        cal = CalClient(os.environ["CAL_API_KEY"])
        st.session_state.cal = cal
        st.session_state.assistant = SchedulingAssistant(cal)
    except CalApiError as err:
        st.error(f"cal.com rejected the request: {err.message}. Check your CAL_API_KEY.")
        st.stop()
    except requests.RequestException:
        st.error("Couldn't reach cal.com. Check your connection and refresh the page.")
        st.stop()
    st.session_state.messages = []
    today = datetime.now(st.session_state.assistant.time_zone)
    st.session_state.calendar_month = (today.year, today.month)


def load_upcoming_bookings():
    """Upcoming bookings, or None if cal.com can't be reached right now."""
    try:
        return st.session_state.cal.list_bookings()
    except (CalApiError, requests.RequestException):
        return None


def to_local(iso_value):
    """A cal.com time in the user's time zone."""
    return datetime.fromisoformat(iso_value).astimezone(st.session_state.assistant.time_zone)


def clock_time(moment):
    return moment.strftime("%I:%M %p").lstrip("0")


def short_date(moment):
    return f"{moment:%a, %b} {moment.day}"


def attendee_names(booking):
    return ", ".join(a["name"] for a in booking.get("attendees", [])) or "no attendees"


# Upcoming meetings (left sidebar)


@st.fragment(run_every=REFRESH_INTERVAL)
def upcoming_panel():
    """List upcoming meetings; click one to see its details."""
    st.header("Upcoming")
    bookings = load_upcoming_bookings()
    if bookings is None:
        st.caption("Couldn't load bookings right now.")
        return
    if not bookings:
        st.caption("Nothing booked.")
    with st.container(height=UPCOMING_HEIGHT, border=False):
        for booking in bookings:
            start = to_local(booking["start"])
            label = (f"**{short_date(start)} · {clock_time(start)}**  \n"
                     f"with {attendee_names(booking)}")
            with st.popover(label, width="stretch"):
                booking_details(booking)
    st.caption(f"Times in {st.session_state.assistant.time_zone.key}")


def booking_details(booking):
    """What the popup for one meeting shows."""
    start, end = to_local(booking["start"]), to_local(booking["end"])
    st.markdown(f"**{booking['title']}**")
    st.markdown(f":material/event: {short_date(start)}, {clock_time(start)} – {clock_time(end)}")
    for attendee in booking.get("attendees", []):
        st.markdown(f":material/person: {attendee['name']} ({attendee['email']})")
    if booking.get("meetingUrl"):
        st.markdown(f":material/videocam: [Join meeting]({booking['meetingUrl']})")
    st.markdown(f":material/notes: {booking.get('description') or '_No notes_'}")


# Month calendar (right column)


def shift_month(delta):
    """Move the calendar back or forward by delta months."""
    year, month = st.session_state.calendar_month
    index = year * 12 + (month - 1) + delta
    st.session_state.calendar_month = (index // 12, index % 12 + 1)


@st.fragment(run_every=REFRESH_INTERVAL)
def calendar_panel():
    """The month calendar with its previous and next buttons."""
    year, month = st.session_state.calendar_month
    previous, label, following = st.columns([1, 3, 1], vertical_alignment="center")
    previous.button("", icon=":material/chevron_left:", help="Previous month",
                    on_click=shift_month, args=(-1,), width="stretch")
    following.button("", icon=":material/chevron_right:", help="Next month",
                     on_click=shift_month, args=(1,), width="stretch")
    label.markdown(f"<div style='text-align:center; font-size:1.1rem'>"
                   f"<b>{calendar.month_name[month]} {year}</b></div>", unsafe_allow_html=True)
    st.html(month_grid_html(year, month, load_upcoming_bookings() or []))
    st.caption("Highlighted days have meetings. Hover for details.")


def month_grid_html(year, month, bookings):
    """A month grid of equal-sized day cells; days with meetings are highlighted."""
    meetings_by_day = defaultdict(list)
    for booking in bookings:
        start = to_local(booking["start"])
        meetings_by_day[start.date()].append(f"{clock_time(start)} with {attendee_names(booking)}")

    today = datetime.now(st.session_state.assistant.time_zone).date()
    cells = [f'<div class="weekday">{name}</div>' for name in ["Su", "Mo", "Tu", "We", "Th", "Fr", "Sa"]]
    for week in calendar.Calendar(firstweekday=6).monthdayscalendar(year, month):
        for day in week:
            if day == 0:
                cells.append("<div></div>")
                continue
            current = date(year, month, day)
            classes = ["day"]
            title = ""
            if current == today:
                classes.append("today")
            if current in meetings_by_day:
                classes.append("busy")
                title = html.escape("\n".join(meetings_by_day[current]), quote=True)
            cells.append(f'<div class="{" ".join(classes)}" title="{title}">{day}</div>')
    return f'{CALENDAR_CSS}<div class="cal-grid">{"".join(cells)}</div>'


# Chat (main column)


def answer(prompt):
    """Show the user's message, get the assistant's reply and keep both."""
    st.session_state.messages.append({"role": "user", "content": prompt})
    with st.chat_message("user"):
        st.markdown(prompt)
    with st.chat_message("assistant"):
        with st.spinner("Working on it..."):
            try:
                reply = st.session_state.assistant.send(prompt)
            except openai.OpenAIError as err:
                reply = f"Sorry, I couldn't reach OpenAI ({err}). Please try again."
        st.markdown(reply)
    st.session_state.messages.append({"role": "assistant", "content": reply})


# Streamlit reruns this script on every interaction; session_state keeps the conversation.
if "assistant" not in st.session_state:
    start_session()

# Page layout: upcoming list on the left, chat in the middle, calendar on the right.
with st.sidebar:
    if st.button("New conversation", icon=":material/add_comment:", width="stretch"):
        start_session()
        st.rerun()
    upcoming_panel()

first_name = st.session_state.assistant.user_name.split(" ")[0]
st.title(f"Welcome to your meeting scheduler, {first_name}" if first_name
         else "Welcome to your meeting scheduler")

chat_column, calendar_column = st.columns([3, 2], gap="large")

with calendar_column:
    calendar_panel()

with chat_column:
    # The conversation scrolls inside this invisible box, newest message at the bottom.
    chat_box = st.container(height=CHAT_HEIGHT, border=False, key="chat_box")
    with chat_box:
        for message in st.session_state.messages:
            with st.chat_message(message["role"]):
                st.markdown(message["content"])

    # Suggestions sit in a placeholder just above the input, so they can be cleared the moment
    # a prompt arrives, before the (slow) reply is generated.
    suggestion_slot = st.empty()
    typed = st.chat_input("Book, reschedule, cancel or check your calendar...")
    example = None
    if not st.session_state.messages and not typed:
        with suggestion_slot.container(key="suggestions"):
            for column, suggestion in zip(st.columns(len(EXAMPLE_PROMPTS)), EXAMPLE_PROMPTS):
                if column.button(suggestion, width="stretch"):
                    example = suggestion
        if example:
            suggestion_slot.empty()
    prompt = typed or example

# The chat area leaves room below the title for the input and, until the conversation starts,
# the suggestions row (3.5rem), so it grows once they are gone.
conversation_started = bool(st.session_state.messages) or bool(prompt)
st.html(PAGE_CSS.replace("CHAT_OFFSET", "17.5rem" if conversation_started else "21rem"))

if prompt:
    with chat_box:
        answer(prompt)
    st.rerun()  # redraw the sidebar and calendar with the change
