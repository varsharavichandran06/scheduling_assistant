"""Chat with the scheduling assistant in the terminal."""

import os

import openai
from dotenv import load_dotenv

from assistant import SchedulingAssistant
from cal_client import CalClient


def main():
    """Read messages and print replies until the user quits."""
    load_dotenv()
    assistant = SchedulingAssistant(CalClient(os.environ["CAL_API_KEY"]))
    print("Scheduling assistant ready. Type 'quit' to exit.\n")

    while True:
        try:
            user_message = input("You: ").strip()
        except (EOFError, KeyboardInterrupt):
            print()
            break
        if user_message.lower() in {"quit", "exit"}:
            break
        if not user_message:
            continue

        # The assistant makes any cal.com calls itself and returns the text to show.
        try:
            reply = assistant.send(user_message)
        except openai.OpenAIError as err:
            reply = f"Sorry, I couldn't reach OpenAI ({err}). Please try again."
        print(f"\nAssistant: {reply}\n")


if __name__ == "__main__":
    main()
