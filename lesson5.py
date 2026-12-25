from dotenv import load_dotenv
load_dotenv(override=True)

from langchain.agents import create_agent
from langchain.tools import tool

# Made-up rent rolls, one per corporation
RENT_ROLLS = {
    "naseer": [
        {"unit": "12", "tenant": "Jane Sample", "rent": 1450,
         "email": "jane.sample@example.com", "known_payers": [], "usual_pay_day": 1},
        {"unit": "14", "tenant": "Omar Test", "rent": 1450,
         "email": "omar.test@example.com", "known_payers": [], "usual_pay_day": 15},
        {"unit": "27", "tenant": "Lisa Demo", "rent": 1350,
         "email": "lisa.demo@example.com", "known_payers": ["Ontario Works"], "usual_pay_day": 1},
    ],
    "raheem": [
        {"unit": "31", "tenant": "John Example", "rent": 2100,
         "email": "john.example@example.com", "known_payers": ["Mary Sample"], "usual_pay_day": 1},
        {"unit": "35", "tenant": "Sara Test", "rent": 2100,
         "email": "sara.test@example.com", "known_payers": [], "usual_pay_day": 3},
    ],
}

# Made-up past payments you already confirmed
PAYMENT_HISTORY = {
    "naseer": [
        {"sender": "ROBERT UNKNOWN", "unit": "14", "amount": 1450, "date": "2026-10-15"},
        {"sender": "ROBERT UNKNOWN", "unit": "14", "amount": 1450, "date": "2026-11-15"},
    ],
    "raheem": [],
}

@tool
def find_by_history(corporation: str, sender: str) -> list:
    """Find past confirmed payments from this sender.
    corporation must be 'naseer' or 'raheem'."""
    sender = sender.lower()
    return [h for h in PAYMENT_HISTORY[corporation]
            if sender in h["sender"].lower()]

@tool
def find_by_email(corporation: str, email: str) -> list:
    """Find units whose tenant email matches the sender's email.
    corporation must be 'naseer' or 'raheem'."""
    email = email.lower()
    return [r for r in RENT_ROLLS[corporation] if r["email"].lower() == email]

@tool
def find_by_name(corporation: str, name: str) -> list:
    """Find units whose tenant or known payer matches a name.
    corporation must be 'naseer' or 'raheem'."""
    name = name.lower()
    return [
        r for r in RENT_ROLLS[corporation]
        if name in r["tenant"].lower()
        or any(name in p.lower() for p in r["known_payers"])
    ]

@tool
def find_by_rent(corporation: str, amount: float) -> list:
    """Find units whose monthly rent equals the amount.
    corporation must be 'naseer' or 'raheem'."""
    return [r for r in RENT_ROLLS[corporation] if r["rent"] == amount]

agent = create_agent(
    model="anthropic:claude-sonnet-4-6",
    tools=[find_by_history, find_by_email, find_by_name, find_by_rent],
    system_prompt=(
        "You match rent payments to units for a landlord. Only search the "
        "corporation you are given. Check clues in this order: payment history, "
        "sender email (if given), name, then amount. Use the payment day only "
        "as a tie-breaker, never on its own. "
        "Reply with: unit, confidence (HIGH = strong clue and amount match, "
        "MEDIUM = only one unit fits by amount or day, UNSURE = several fit or "
        "none), and a one-line reason. Never guess. If UNSURE, list the options."
    ),
)

payments = [
    # Known payer (mother pays for her son)
    "Corporation: raheem. MARY SAMPLE sent $2,100 on 2026-12-01. Message: rent",
    # Unknown name, but history shows this sender before
    "Corporation: naseer. ROBERT UNKNOWN sent $1,450 on 2026-12-15. Message: rent",
    # Name doesn't match, but email does
    "Corporation: naseer. J SAMPLE (jane.sample@example.com) sent $1,450 on 2026-12-01.",
    # No clues except amount: two units fit, so the answer should be UNSURE
    "Corporation: raheem. NEW PERSON sent $2,100 on 2026-12-10. Message: rent",
]

for p in payments:
    print("#" * 60)
    print("PAYMENT:", p)
    result = agent.invoke({"messages": [{"role": "user", "content": p}]})
    for msg in result["messages"]:
        msg.pretty_print()