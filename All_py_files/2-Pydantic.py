from langchain_google_genai import ChatGoogleGenerativeAI
from dotenv import load_dotenv
from typing import TypedDict
from langgraph.graph import StateGraph , START, END
import io
from PIL import Image
from pydantic import BaseModel , Field
from langgraph.graph import StateGraph , START, END
import os

load_dotenv()

os.environ["GOOGLE_API_KEY"]= os.getenv("GOOGLE_API_KEY")

llm = ChatGoogleGenerativeAI(model = "gemini-2.5-flash")

# Step 1: Define schema in pydantic

class graph_schema(BaseModel):
    topic: str = Field(description="The topic to discuss")
    post : str = Field(description="The LinkedIn post content")
    curated_post : str = Field(description="The curated LinkedIn post content")

# demo_object = graph_schema(
#     topic = "Artificial Intelligence",
#     post = "AI is transforming the world in unprecedented ways, from healthcare to finance, and it's crucial to stay informed about its latest developments.",
#     curated_post = ""
# )

# print(demo_object)

# step 2 : create a nods functions 
def create_post (state: graph_schema) -> graph_schema:
    # convert pydantic model to dict
    state= state.model_dump()
    topic = state["topic"]
    response = llm.invoke(f"Create a LinkedIn post about{topic}").content
    state["post"] = response
    return state

def curate_post(state: graph_schema) -> graph_schema:
    state = state.model_dump()
    post = state["post"]
    finetune_post = llm.invoke(f"Curate the following LinkedIn post into GENZ style {post}").content 
    state["curated_post"]= finetune_post
    return state 

# STEP 2: CREATE AND COMPILE THE GRAPH 

graph= StateGraph(graph_schema)

# adding nodes
graph.add_node("create_post", create_post)
graph.add_node("curate_post", curate_post)

# adding edges
graph.add_edge(START, "create_post")
graph.add_edge("create_post", "curate_post")
graph.add_edge("curate_post", END)

final_graph = graph.compile()

# png_data = final_graph.get_graph().draw_mermaid_png()

# image = Image.open(io.BytesIO(png_data))
# image.save("graph.png")

# print("Graph saved as graph.png")

# STEP 3: INVOKE THE GRAPH
response = final_graph.invoke({"topic": "Artificial_intelligence" , "post": "" , "curated_post": ""})
print(response)