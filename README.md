# Scheduling Assistant

A conversational assistant that manages your [cal.com](https://cal.com) calendar. Talk to it in
plain language; it books, lists, cancels and reschedules meetings for you.

## What you can do

- **Book** a meeting: say what and when, and it asks for anything else cal.com needs
  (such as the attendee's name and email).
- **See** your upcoming meetings, or what's on a given day.
- **Cancel** a meeting.
- **Reschedule** a meeting to another time.

It always confirms with you before booking, cancelling or rescheduling. A few examples:

> Book a 30-min meeting with Sam tomorrow at 2 pm

> What's on my calendar this week?

> Move my Wednesday 1 pm to Thursday morning

## How it works

1. You type a request in the web app (or the terminal).
2. An OpenAI model reads it and decides which cal.com action to take: list bookings, find open
   slots, book, cancel or reschedule.
3. The app makes that call to the cal.com API and passes the result back to the model.
4. The model replies in plain language, asking you for any missing detail or confirmation first.

Your event types, their required fields and your time zone are read from your cal.com account,
and availability is decided by cal.com itself, so it works with any cal.com account.

## Requirements

Have these ready before you start:

- **Git** and **Python 3.10+**
- A **cal.com API key**: sign up at <https://cal.com>, then go to Settings → Developer → API keys
  and create a key. The account needs at least one event type (see Event Types).
- An **OpenAI API key**: create one at <https://platform.openai.com/api-keys>. The account needs
  API credit.

## Setup

1. Clone the repository:

   ```bash
   git clone https://github.com/varsharavichandran06/scheduling_assistant.git
   cd scheduling_assistant
   ```

2. Create and activate a virtual environment:

   ```bash
   python -m venv .venv
   ```

   | System | Activate with |
   | --- | --- |
   | macOS / Linux | `source .venv/bin/activate` |
   | Windows (PowerShell) | `.venv\Scripts\Activate.ps1` |
   | Windows (Command Prompt) | `.venv\Scripts\activate.bat` |
   | Windows (Git Bash) | `source .venv/Scripts/activate` |

3. Install the dependencies:

   ```bash
   pip install -r requirements.txt
   ```

4. Create your `.env` file from the example:

   ```bash
   cp .env.example .env
   ```

5. Open `.env` and replace the placeholders with your keys:

   ```
   CAL_API_KEY=your_cal_com_api_key
   OPENAI_API_KEY=your_openai_api_key
   ```

## Run

Web app:

```bash
streamlit run app.py
```

It opens in your browser. The chat is in the middle, your upcoming meetings are on the left and a
calendar of your bookings is on the right. Use **New conversation** to start over.

Terminal version:

```bash
python chat.py
```

Type `quit` to exit.
