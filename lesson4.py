from dotenv import load_dotenv
load_dotenv(override=True)

from langchain_core.documents import Document
from langchain_community.retrievers import BM25Retriever
from langchain_core.prompts import ChatPromptTemplate
from langchain.chat_models import init_chat_model

# 1. Your rule book (from your operations summary)
rules = [
    "N4 notice (non-payment of rent): only unpaid rent can be claimed, never deposits. "
    "The amount must be exact or the notice is invalid. The termination date must be "
    "at least 7 days after the notice is served. Use the current N4 form.",
    "Before serving an N4: check the bank, not just email, for every payment, "
    "including branch deposits, money orders and social assistance payments.",
    "Last month's rent deposit: it can only pay the last month of the tenancy. "
    "It can never be used to pay arrears. Interest is owed to the tenant yearly.",
    "Key deposit: refundable when the keys are returned.",
    "Entry into a unit: give 24 hours' written notice, and enter only between 8 am and 8 pm.",
    "Rent increases: follow the provincial guideline and give 90 days' written notice.",
    "Outgoing emails: every email is shown to the owner in final form and sent "
    "only after explicit approval.",
]
docs = [Document(page_content=r) for r in rules]

# 2. The "librarian" that finds the 2 most relevant rules
retriever = BM25Retriever.from_documents(docs, k=2)

# 3. The AI, told to use ONLY the rules it's given
prompt = ChatPromptTemplate.from_messages([
    ("system", "Answer using ONLY the rules below. If they don't cover the "
               "question, say: The rules don't cover this. Answer in 2-3 sentences."
               "\n\nRules:\n{rules}"),
    ("human", "{question}"),
])
model = init_chat_model("anthropic:claude-sonnet-4-6")
chain = prompt | model

def ask(question):
    found = retriever.invoke(question)
    rules_text = "\n".join("- " + d.page_content for d in found)
    answer = chain.invoke({"rules": rules_text, "question": question})
    print("Q:", question)
    print("Rules used:\n" + rules_text)
    print("A:", answer.content, "\n")

ask("Can I use the last month's rent deposit to pay a tenant's arrears?")
ask("How much notice do I need before entering a unit?")
ask("Can I charge a tenant for a broken window?")