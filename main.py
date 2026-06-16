"""
main.py
=======
The chat loop you actually run:  python main.py

Type a message, press Enter. The agent answers, using its tools when helpful.
Type 'exit' or 'quit' (or press Ctrl+C) to leave.
"""

from agent import Agent


def main():
    print("=" * 56)
    print("        AI TOOL-CALLING AGENT  (Llama 3.3 via Groq)")
    print("=" * 56)
    print("Try:  'what is 4821 * 39?'")
    print("      'remind me to email the weekly report'")
    print("      'list my notes'   |   'what time is it?'")
    print("Type 'exit' to quit.\n")

    try:
        agent = Agent()
    except RuntimeError as e:
        print("Setup error:", e)
        return

    while True:
        try:
            user_input = input("you > ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\nbye!")
            break

        if not user_input:
            continue
        if user_input.lower() in {"exit", "quit"}:
            print("bye!")
            break

        try:
            reply = agent.ask(user_input)
        except Exception as e:
            print("ai  > [error: %s]\n" % e)
            continue

        print(f"ai  > {reply}\n")


if __name__ == "__main__":
    main()
