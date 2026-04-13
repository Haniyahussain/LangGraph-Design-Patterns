from langchain_google_genai import ChatGoogleGenerativeAI
from dotenv import load_dotenv
from typing import TypedDict , Annotated , List
from langgraph.graph import StateGraph , START, END
import matplotlib.pyplot as plt
import io
from PIL import Image
from langgraph.graph.message import add_messages
from langgraph.checkpoint.memory import InMemorySaver
import pprint as pp
from langchain_core.messages import HumanMessage
import os

load_dotenv()

os.environ["GOOGLE_API_KEY"]= os.getenv("GOOGLE_API_KEY")

llm = ChatGoogleGenerativeAI(model = "gemini-2.5-flash")

# response= llm.invoke("What is the capital of Pakistan?")
# print(response.content)


#Step 1: Define the Schema/State

class graph_schema(TypedDict):
    messages: Annotated[List , add_messages]

# Step 2 : Create a node function
def welcome(state : graph_schema) -> graph_schema:
    curr_message = state["messages"]

    response = llm.invoke(curr_message).content

    return {"messages": [{"role": "assistant", "content": response}]}

# Step 3 : create the state graph
graph = StateGraph(graph_schema)

# adding node
graph.add_node("welcome", welcome)

# add edges
graph.add_edge(START , "welcome")
graph.add_edge("welcome", END)

# STEP 4: compile the graph with the checkpoint
checkpoint = InMemorySaver()
first_graph = graph.compile(checkpointer= checkpoint)

# png_data = first_graph.get_graph().draw_mermaid_png()

# image = Image.open(io.BytesIO(png_data))
# image.save("graph.png")

# print("Graph saved as graph.png")

# Step 5: Run the graph

response = first_graph.invoke(
    {"messages": [{"role": "user", "content": "my name is haniya"}]},
    {"configurable": {"thread_id": "3"}}
    
)

response = first_graph.invoke(
    {"messages": [{"role": "user", "content": "What is my name?"}]},
    {"configurable": {"thread_id": "3"}}
)

for message in response['messages']:
    message.pretty_print()
