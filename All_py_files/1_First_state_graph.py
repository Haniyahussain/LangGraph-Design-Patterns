from langchain_google_genai import ChatGoogleGenerativeAI
from dotenv import load_dotenv
from typing import TypedDict
from langgraph.graph import StateGraph , START, END
import matplotlib.pyplot as plt
import io
from PIL import Image

import os

load_dotenv()

os.environ["GOOGLE_API_KEY"]= os.getenv("GOOGLE_API_KEY")

llm = ChatGoogleGenerativeAI(model = "gemini-2.5-flash")

# response= llm.invoke("What is the capital of Pakistan?")
# print(response.content)


#Step 1: Define the Schema/State

class graph_schema(TypedDict):
    name: str
    message: str

# Step 2 : Create a node function
def welcome(state : graph_schema) -> graph_schema:
    curr_name = state["name"]
    curr_message = state["message"]

    response = llm.invoke(f"My name is {curr_name}. {curr_message}").content

    state["message"] = f"your message was {curr_message} and here is my {response}"

    return state 

# Step 3 : create the state graph
graph = StateGraph(graph_schema)

# adding node
graph.add_node("welcome", welcome)

# add edges
graph.add_edge(START , "welcome")
graph.add_edge("welcome", END)

# STEP 4: compile the graph 
first_graph = graph.compile()

# png_data = first_graph.get_graph().draw_mermaid_png()

# image = Image.open(io.BytesIO(png_data))
# image.save("graph.png")

# print("Graph saved as graph.png")

# Step 5: Run the graph

response = first_graph.invoke({"name": "HANIYA", "message": "HOW ARE YOU?"})
print(response)