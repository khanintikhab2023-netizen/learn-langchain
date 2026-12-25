from dotenv import load_dotenv
from langchain.chat_models import init_chat_model


load_dotenv(override=True)

model = init_chat_model("anthropic:claude-sonnet-4-6")
print(model.invoke("Explain LangChain in 2 lines.").content)