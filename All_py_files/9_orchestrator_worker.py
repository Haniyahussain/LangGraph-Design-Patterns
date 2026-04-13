from langchain_google_genai import ChatGoogleGenerativeAI
from dotenv import load_dotenv
from typing import TypedDict , Literal , List
from langgraph.graph import StateGraph , START, END
import io
from PIL import Image
from pydantic import BaseModel , Field
import os
from concurrent.futures import ThreadPoolExecutor
from langchain_core.prompts import ChatPromptTemplate

load_dotenv()

os.environ["GOOGLE_API_KEY"]= os.getenv("GOOGLE_API_KEY")

llm = ChatGoogleGenerativeAI(model = "gemini-2.5-flash")

# ORCHESTRATOR SCHEMA 

class llm_schema(BaseModel):
    tasks : List[str] = Field(..., description="A list of tasks to be performed by the worker")

llm_with_schema = llm.with_structured_output(llm_schema)
# response = llm_with_schema.invoke("what is 2+2 and what is the definition of Airthmetics and also what is the definition of AI?")
# print(response)

# GRAPH SCHEME
class graph_schema(TypedDict):
    tasks : List[str]
    query: str
    results : List[str]
    summary: str

# Create an Orchestrator node function 
def orchestrator_node(state: graph_schema) -> graph_schema:
    user_query = state["query"]

    prompts = ChatPromptTemplate.from_messages(
        [
            ("system", "You are an orchestrator that breaksdown a user query into list of tasks for the worker"),
            ("user", f"User query: {user_query}, here is the user query. breakdown ito list of tasks for the worker")
        ]
    )

    chains = prompts | llm_with_schema

    response = chains.invoke({"user_query": user_query})
    state["tasks"]= response.tasks

    return state


# Create the Worker Node which will generate the parallel threads and functions for the threads
# functon for thread
def execute(query: str):
    response = llm.invoke(f"please execute this task {query}")
    return response.content


def worker_node(state: graph_schema) -> graph_schema:
    tasks = state["tasks"]
    results = []

    with ThreadPoolExecutor(max_workers=len(tasks)) as executor:
        results_futures = executor.map(execute , tasks)
        for result in results_futures:
            results.append(result)

    state["results"]= results
    return state

# Collector node (optional)
def collector_node(state: graph_schema) -> graph_schema:
    results = state["results"]
    prompt = ChatPromptTemplate.from_messages(
        [
            ("system", "You are a collector that summarizes the result from the worker"),
            ("user", f"Here are the results: {results} , Please summarize the results in a concise manner")
        ]
    )

    chains = prompt | llm
    summary = chains.invoke({"results": results})
    state["summary"] = summary
    return state

# Creating graph and compile it 
graph= StateGraph(graph_schema)

graph.add_node("orchestrator_node", orchestrator_node)
graph.add_node("worker_node", worker_node)
graph.add_node("collector_node", collector_node)

graph.add_edge(START , "orchestrator_node")
graph.add_edge("orchestrator_node", "worker_node")
graph.add_edge("worker_node", "collector_node")
graph.add_edge("collector_node", END)

final_graph = graph.compile()

# png_data = final_graph.get_graph().draw_mermaid_png()

# image = Image.open(io.BytesIO(png_data))
# image.save("graph.png")

# print("Graph saved as graph.png")

# STEP 3: INVOKE THE GRAPH
response = final_graph.invoke({"tasks": [],
                               "query":"What is the capital of pakistan, and what is the population of pakistan, and who is the ex prime-minister of pakistan?",
                               "results":[],
                               "summary":""
                               })
print(response)

   