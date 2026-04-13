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
class llm_gen(BaseModel):
    joke :str = Field(..., description="Create a joke based on the given topic")

class llm_eval(BaseModel):
    jokes_flag : Literal["funny", "not funny"] = Field(..., description="Whether the joke is funny or not")
    feedback : str = Field(..., description="whether the joke is funny or not")

llm_with_gen = llm.with_structured_output(llm_gen)
llm_with_eval = llm.with_structured_output(llm_eval)
# response = llm_with_schema.invoke("what is 2+2 and what is the definition of Airthmetics and also what is the definition of AI?")
# print(response)

# GRAPH SCHEME
class graph_schema(TypedDict):
    topic: str
    joke : str
    jokes_flag: str
    feedback: str
    max_iterations : int

# Create Generator and evaluator node 
def generate_node(state: graph_schema)-> graph_schema:
    topic = state["topic"]

    if state["feedback"]:
        response = llm_with_gen.invoke(f"Please modify the following joke {state['joke']} based on the following feedback {state['feedback']}")
    else:
        response = llm_with_gen.invoke(f"Create a joke about the following topic: {topic}")

    
    return {
        "joke": response.joke
    }
   
   
def evaluate_node(state: graph_schema) -> graph_schema:
    joke = state["joke"]
    iterations = state["max_iterations"]

    prompt = ChatPromptTemplate.from_messages(
        [
            ("system", "You are comedy critic. Your job is to evaluate the following joke and provide feedback"),
            ("user", "Evaluate the following joke: {joke}\nRespond with 'funny' or 'not funny' and provide and provide feedback if it's not funny")
        ]
    )

    chains = prompt| llm_with_eval
    response = chains.invoke({"joke": joke})

    return{
        "jokes_flag" : response.jokes_flag,
        "feedback" :  response.feedback,
        "max_iterations": iterations + 1 
    }
    

# create the condition iteration function 
def conditional_iteration(state: graph_schema) -> graph_schema:
    iteration = state["max_iterations"]

    if  iteration <=5 and state["jokes_flag"] != "funny":
        return "evaluate_node"
    else:
        return "end"
    
# CREATE THE GRAPH AND COMPILE
graph = StateGraph(graph_schema)

graph.add_node("generate_node", generate_node)
graph.add_node("evaluate_node", evaluate_node)

graph.add_edge(START , "generate_node")
graph.add_conditional_edges("generate_node", conditional_iteration, {"evaluate_node": "evaluate_node", "end": END})
graph.add_edge("evaluate_node", "generate_node")
# graph.add_edge("generate_node", END)

final_graph = graph.compile()

# png_data = final_graph.get_graph().draw_mermaid_png()

# image = Image.open(io.BytesIO(png_data))
# image.save("graph.png")

# print("Graph saved as graph.png")

# STEP 3: INVOKE THE GRAPH
for chunk in final_graph.stream(
    {
        "topic": "Cars",
        "joke":"",
        "jokes_flag":"",
        "feedback":"",
        "max_iterations": 0
                            
    },
    stream_mode="update"
):
    print(chunk)