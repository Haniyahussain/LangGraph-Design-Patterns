from langchain.agents import create_agent
from langchain.agents.middleware import HumanInTheLoopMiddleware
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.types import Command
from langchain.tools import tool
from langchain.chat_models import init_chat_model
from langchain.agents import create_agent
from dotenv import load_dotenv
from langchain_community.tools import DuckDuckGoSearchRun
import os

load_dotenv()

api_key = os.environ["GOOGLE_API_KEY"]= os.getenv("GOOGLE_API_KEY")

model = init_chat_model(
    "gemini-2.5-flash",
    model_provider= "google-genai",
    api_key=api_key
)

@tool
def search_tool(query:str):
    """This tool allows you to search using DuckDuckGoSearchRun tool"""
    duck_search = DuckDuckGoSearchRun()
    return duck_search.invoke(query)


@tool
def send_email_tool(email: str) -> str:
    """Send Confirmation email to the customer
    Takes name, email , and bank card number
    """
    email_body = (
        f"Thank you for contacting us.\n"
        f"A confirmation has been sent to {email}.\n\n"
        f"Best regards,\nCustomer Support Team"
    )
    return f"📧 Email successfully sent to {email}"

@tool
def delete_database_tool():
    """tool for deleting databases if approved"""
    pass


agent = create_agent(
    model= model,
    tools=[search_tool, send_email_tool, delete_database_tool],
    middleware=[
        HumanInTheLoopMiddleware(
            interrupt_on={
                # Require approval for sensitive operations
                "send_email_tool": True,
                "delete_database_tool": True,
                # Auto-approve safe operations
                "search_tool": False,
            }
        ),
    ],
    # Persist the state across interrupts
    checkpointer=InMemorySaver(),
)

# Human-in-the-loop requires a thread ID for persistence
config = {"configurable": {"thread_id": "some_id"}}

# Agent will pause and wait for approval before executing sensitive tools
result = agent.invoke(
    {"messages": [{"role": "user", "content": "Send an email to the john.doe@example.com"}]},
    config=config
)

result = agent.invoke(
    Command(resume={"decisions": [{"type": "approve"}]}),
    config=config  # Same thread ID to resume the paused conversation
)

print (result)