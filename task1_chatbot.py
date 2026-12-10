"""Task 1: Rule-based chatbot using pattern matching (regular expressions)."""
import random
import re
from datetime import datetime

# (pattern, possible responses). The first matching rule wins.
RULES = [
    (r"\b(hi|hello|hey)\b", ["Hello! How can I help you?", "Hi there!"]),
    (r"\bhow are you\b", ["I'm doing well, thanks for asking!"]),
    (r"\b(your name|who are you)\b", ["I'm RuleBot, a simple rule-based chatbot."]),
    (r"\bhelp\b|\bwhat can you do\b",
     ["I can greet you, tell the time or date, tell a joke, and talk about AI."]),
    (r"\btime\b", [lambda m: datetime.now().strftime("It is %I:%M %p.")]),
    (r"\b(date|today)\b", [lambda m: datetime.now().strftime("Today is %d %B %Y.")]),
    (r"\bmy name is (\w+)", [lambda m: f"Nice to meet you, {m.group(1).title()}!"]),
    (r"\bjoke\b", ["Why do programmers prefer dark mode? Because light attracts bugs."]),
    (r"\b(ai|artificial intelligence)\b",
     ["AI is the field of building systems that do tasks needing human-like intelligence."]),
    (r"\b(thanks|thank you)\b", ["You're welcome!"]),
]
EXIT_PATTERN = r"\b(bye|exit|quit|goodbye)\b"
FALLBACK = "Sorry, I don't understand that. Type 'help' to see what I can do."


def get_response(text):
    text = text.lower().strip()
    for pattern, responses in RULES:
        match = re.search(pattern, text)
        if match:
            reply = random.choice(responses)
            return reply(match) if callable(reply) else reply
    return FALLBACK


def main():
    print("RuleBot: Hi! Type 'bye' to exit.")
    while True:
        try:
            user = input("You: ")
        except (EOFError, KeyboardInterrupt):
            print()
            break
        if re.search(EXIT_PATTERN, user.lower()):
            print("RuleBot: Goodbye!")
            break
        print("RuleBot:", get_response(user))


if __name__ == "__main__":
    main()
