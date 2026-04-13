from langchain_google_genai import ChatGoogleGenerativeAI
from dotenv import load_dotenv
from typing import TypedDict
from langgraph.graph import StateGraph , START, END
import io
from PIL import Image
from pydantic import BaseModel , Field
import os

load_dotenv()

os.environ["GOOGLE_API_KEY"]= os.getenv("GOOGLE_API_KEY")

llm = ChatGoogleGenerativeAI(model = "gemini-2.5-flash")

# Step 1: Define schema in pydantic

class graph_schema(TypedDict):
    topic: str
    Instragram: str
    linkedin: str
    twitter: str


# step 2 : create a nods functions 
def create_post_instgram (state: graph_schema) -> graph_schema:
    topic = state["topic"]
    response = llm.invoke(f"Create a Instagram post about{topic} , keep the tone friendly").content
    state["Instagram"] = response
    return {'Instragram': response}

def create_post_twitter(state: graph_schema) -> graph_schema:
    topic = state["topic"]
    response = llm.invoke(f"Create a twitter post about{topic} , keep the tone quick").content
    state["twitter"] = response
    return {'twitter': response}

def create_post_linkedin(state: graph_schema) -> graph_schema:
    topic = state["topic"]
    response = llm.invoke(f"Create a linkedin post about{topic} , keep the tone professional").content
    state["linkedin"] = response
    return {'linkedin': response}


# STEP 2: CREATE AND COMPILE THE GRAPH 

graph= StateGraph(graph_schema)

# adding nodes
graph.add_node("create_post_instagram", create_post_instgram)
graph.add_node("create_post_twitter", create_post_twitter)
graph.add_node("create_post_linkedin", create_post_linkedin)

# adding edges
graph.add_edge(START, "create_post_instagram")
graph.add_edge(START,"create_post_twitter")
graph.add_edge(START, "create_post_linkedin")

graph.add_edge("create_post_instagram", END)
graph.add_edge("create_post_twitter", END)
graph.add_edge("create_post_linkedin", END)

final_graph = graph.compile()

# png_data = final_graph.get_graph().draw_mermaid_png()

# image = Image.open(io.BytesIO(png_data))
# image.save("graph.png")

# print("Graph saved as graph.png")

# # STEP 3: INVOKE THE GRAPH
response = final_graph.invoke({"topic": "Artificial_intelligence" ,
                               "Instragram": "",
                               "linkedin":"",
                               "twitter":""})
print(response)