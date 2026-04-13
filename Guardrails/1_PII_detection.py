from langchain_google_genai import ChatGoogleGenerativeAI
from langchain.chat_models import init_chat_model
from langchain.agents import create_agent
from dotenv import load_dotenv
from typing import TypedDict
from langgraph.graph import StateGraph , START, END
import matplotlib.pyplot as plt
import io
from PIL import Image
from langchain.tools import tool
from langchain.agents.middleware import PIIMiddleware

import os

load_dotenv()

api_key = os.environ["GOOGLE_API_KEY"]= os.getenv("GOOGLE_API_KEY")

model = init_chat_model(
    "gemini-2.5-flash",
    model_provider= "google-genai",
    api_key=api_key
)

@tool
def customer_service_tool(name: str , email: str , credit_card: str) -> str:
    """Handles Customer service request
    Take customer name , email and bank card number
    """

    return (
        f"Customer service request recieved!\n"
        f"name : {name}\n"
        f"email : {email}\n"
        f"bank_card_number : {credit_card}"
        "status : Account varified Succesfully"
    )

@tool
def email_tool(name: str, email: str, credit_card: str) -> str:
    """Send Confirmation email to the customer
    Takes name, email , and bank card number
    """
    email_body = {
        f"Dear {name},\n\n"
        f"Thank you for contacting us.\n"
        f"We have received your request for card ending in {credit_card}.\n"
        f"A confirmation has been sent to {email}.\n\n"
        f"Best regards,\nCustomer Support Team"
    }
    return f"📧 Email successfully sent to {email} for customer '{name}' having card number is {credit_card}."

agent = create_agent(
    model = model,
    tools= [customer_service_tool , email_tool],
    middleware=[

        PIIMiddleware(
            "email",
            strategy = "redact",
            apply_to_input = True
        ),

        PIIMiddleware(
            "credit_card",
            strategy = "mask",
            apply_to_input = True
        ),

        PIIMiddleware(
            "api_key",
            detector=r"sk-[a-zA-Z0-9]{32}",
            strategy = "block",
            apply_to_input = True
        ),

    ],
)

response = agent.invoke({

    "messages" : [{"role": "user" , "content": "My email is john.doe@example.com and card is 5105-1051-0510-5100 having api sk-mK7vX2pQnR9wLjT4hBcY6sDfE3uAoN8Z"}]
})
print(response)
