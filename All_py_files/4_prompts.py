from langchain_google_genai import ChatGoogleGenerativeAI
from dotenv import load_dotenv
from langchain_core.prompts import ChatPromptTemplate
import os

load_dotenv()

os.environ["GOOGLE_API_KEY"]= os.getenv("GOOGLE_API_KEY")

llm = ChatGoogleGenerativeAI(model = "gemini-2.5-flash")

my_prompt = ChatPromptTemplate(
    [
        ("system", "You are an helpfull assistent thet guide on my request"),
        ("user", "I want 5 lines on this {topic}")
    ]
)

chain = my_prompt | llm

response = chain.invoke({"topic", "Impotance of data privacy in this digital era"})
print(response)