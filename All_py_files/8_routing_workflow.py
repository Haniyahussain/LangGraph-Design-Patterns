from langchain_google_genai import ChatGoogleGenerativeAI
from dotenv import load_dotenv
from typing import TypedDict , Literal
from langgraph.graph import StateGraph , START, END
import io
from PIL import Image
from pydantic import BaseModel , Field
import os

load_dotenv()

os.environ["GOOGLE_API_KEY"]= os.getenv("GOOGLE_API_KEY")

llm = ChatGoogleGenerativeAI(model = "gemini-2.5-flash")

# LLM Pydantic schema

class llm_schema(BaseModel):
    category : Literal["Instagram", "linkedin", "twitter"]= Field(... , description="Category about the post to generate")
    topic : str = Field(..., description="Topic of the post to generate")

llm_with_schema = llm.with_structured_output(llm_schema)

# response= llm_with_schema.invoke("I want to generate a post for twitter about AI")
# print(response)

# Step 1: Define state schema in typeddict

class graph_schema(TypedDict):
    input: str
    category : str
    topic : str
    post : str


# step 2 : create a nods functions 
def decider(state: graph_schema) -> graph_schema:
    input = state["input"]
    result = llm_with_schema.invoke(input)

    state["category"] = result.category
    state["topic"]= result.topic
    return state

def create_post_instgram (state: graph_schema) -> graph_schema:
    topic = state["topic"]
    response = llm.invoke(f"Create a Instagram post about{topic} , keep the tone friendly").content
    state["post"] = response
    return {'post': response}

def create_post_twitter(state: graph_schema) -> graph_schema:
    topic = state["topic"]
    response = llm.invoke(f"Create a twitter post about{topic} , keep the tone quick").content
    state["post"] = response
    return {'post': response}

def create_post_linkedin(state: graph_schema) -> graph_schema:
    topic = state["topic"]
    response = llm.invoke(f"Create a linkedin post about{topic} , keep the tone professional").content
    state["post"] = response
    return {'post': response}

# conditional edge node function 
def condition(state: graph_schema) -> graph_schema:
    category = state["category"]

    if category == "Instagram":
        return "create_post_instgram"
    if category == "linkedin":
        return "create_post_linkedin"
    if category == "twitter":
        return "create_post_twitter"
    else:
        ValueError("Category is not found")


# STEP 2: CREATE AND COMPILE THE GRAPH 

graph= StateGraph(graph_schema)

# adding nodes
graph.add_node("decider", decider)
graph.add_node("create_post_instagram", create_post_instgram)
graph.add_node("create_post_twitter", create_post_twitter)
graph.add_node("create_post_linkedin", create_post_linkedin)

# adding edges
graph.add_edge(START, "decider")
graph.add_conditional_edges("decider", condition,{
    "create_post_instagram": "create_post_instagram",
    "create_post_linkedin": "create_post_linkedin",
    "create_post_twitter" : "create_post_twitter"
})


graph.add_edge("create_post_instagram", END)
graph.add_edge("create_post_twitter", END)
graph.add_edge("create_post_linkedin", END)

final_graph = graph.compile()

# png_data = final_graph.get_graph().draw_mermaid_png()

# image = Image.open(io.BytesIO(png_data))
# image.save("graph.png")

# print("Graph saved as graph.png")

# # STEP 3: INVOKE THE GRAPH
response = final_graph.invoke({"input": "Generate twitter post on AI",
                               "category":"",
                               "topic":"",
                               "post":""
                               })
print(response)