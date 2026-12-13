from dotenv import load_dotenv
from langchain_google_genai import ChatGoogleGenerativeAI
from src.llm import get_llm
load_dotenv()

model=get_llm(0.3)

print(model.invoke("Say hello in one sentence").text)