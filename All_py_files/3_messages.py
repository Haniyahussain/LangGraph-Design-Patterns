from langchain_google_genai import ChatGoogleGenerativeAI
from dotenv import load_dotenv
from langchain_core.messages import HumanMessage , AIMessage
from typing import TypedDict , List , Annotated
from langgraph.graph import StateGraph , START , END
import os
import pprint
from operator import add

load_dotenv()

os.environ["GOOGLE_API_KEY"]= os.getenv("GOOGLE_API_KEY")

llm = ChatGoogleGenerativeAI(model = "gemini-2.5-flash")

# response= llm.invoke([HumanMessage(content="What is the capital of Pakistan?")])
# print(response.content)

class graph_schema(TypedDict):
    message_manual: List
    message_auto: Annotated [List , add]

def create_post (state: graph_schema) -> graph_schema:
    message_manual = state["message_manual"]
    response = llm.invoke(message_manual).content
    response_ai = [AIMessage(content=response)]

    state["message_manual"] = message_manual + response_ai

    message_auto = state["message_auto"]
    response_auto = llm.invoke(message_auto).content
    response_ai_auto = [AIMessage(content=response_auto)]

    state["message_auto"]= response_ai_auto
    return state


def curate_post(state: graph_schema) -> graph_schema:
    message_manual = state["message_manual"]
    response = llm.invoke(f"formate the message properly {message_manual}").content
    response_ai = [AIMessage(content=response)]

    state["message_manual"] = message_manual + response_ai

    message_auto = state["message_auto"]
    response_auto = llm.invoke(f"format the message ptoperly {message_auto}").content
    response_ai_auto = [AIMessage(content=response_auto)]

    state["message_auto"]= response_ai_auto
    return state

graph= StateGraph(graph_schema)

# adding nodes
graph.add_node("create_post", create_post)
graph.add_node("curate_post", curate_post)

# adding edges
graph.add_edge(START, "create_post")
graph.add_edge("create_post", "curate_post")
graph.add_edge("curate_post", END)

final_graph = graph.compile()

response = final_graph.invoke({"message_manual":[HumanMessage(content="The importance of data privacy in digital era")],
                               "message_auto":[HumanMessage(content="The importance of data privacy in digital era")]})
pprint.pprint(response)



