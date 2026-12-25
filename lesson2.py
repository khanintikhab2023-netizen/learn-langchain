from dotenv import load_dotenv
load_dotenv(override=True)

from langchain.chat_models import init_chat_model
from langchain.messages import SystemMessage, HumanMessage

model = init_chat_model("anthropic:claude-sonnet-4-6")

# One set of house rules per corporation
COMMON_RULES = (
    "You write emails to residential tenants in Kingston, Ontario. "
    "Be polite, brief and factual. Never threaten the tenant. "
)

HOUSE_STYLES = {
    "naseer": SystemMessage(
        "You work for Al Naseer Holding Inc. " + COMMON_RULES +
        "Sign off as:\nProperty Management\nAl Naseer Holding Inc."
    ),
    "raheem": SystemMessage(
        "You work for Al Raheem Holding Inc. " + COMMON_RULES +
        "Sign off as:\nProperty Management\nAl Raheem Holding Inc."
    ),
}

def draft_short_rent_email(corp, tenant, unit, rent, paid):
    if corp not in HOUSE_STYLES:
        raise ValueError(f"Unknown corporation: {corp}")
    house_style = HOUSE_STYLES[corp]

    owing = rent - paid  # Python does the maths, not the AI
    ask = HumanMessage(
        f"Draft an email to {tenant} in Unit {unit}. Rent is ${rent}; "
        f"we received ${paid}. Ask them to pay the remaining "
        f"${owing} by the 7th, and to ignore this if already paid."
    )
    return model.invoke([house_style, ask]).content

# Try one tenant from each corporation (made-up names)
tests = [
    ("naseer", "Jane Sample", 12, 1450, 1200),
    ("raheem", "John Example", 31, 2100, 1800),
]

for corp, tenant, unit, rent, paid in tests:
    print("=" * 50)
    print(f"Corporation: {corp} | Unit {unit}")
    print("=" * 50)
    draft = draft_short_rent_email(corp, tenant, unit, rent, paid)
    print(draft)

    answer = input("\nApprove this draft? (y/n) ")
    if answer.lower() == "y":
        print("Approved. Sending comes in a later lesson.\n")
    else:
        print("Not approved. Nothing was sent.\n")