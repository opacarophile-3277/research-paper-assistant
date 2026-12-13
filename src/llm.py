from dotenv import load_dotenv
import os
from langchain_google_genai import ChatGoogleGenerativeAI

load_dotenv()

GEMINI_MODEL = os.getenv(
    "GEMINI_MODEL",
    "gemini-3.1-flash-lite"
)
def get_llm(temperature=0.2):
    return ChatGoogleGenerativeAI(
        model=GEMINI_MODEL,
        temperature=temperature
    )