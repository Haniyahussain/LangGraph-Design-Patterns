from langchain_google_genai import ChatGoogleGenerativeAI
from dotenv import load_dotenv
from langchain_community.tools import DuckDuckGoSearchRun
from langchain_community.retrievers import ArxivRetriever
from langchain_community.tools import ArxivQueryRun
from langchain_community.utilities import ArxivAPIWrapper
from langchain_community.tools import WikipediaQueryRun
from langchain_community.utilities import WikipediaAPIWrapper
from langchain_core.prompts import ChatPromptTemplate
from typing import TypedDict , List
from langchain.tools import tool
from langchain_core.messages import ToolMessage, HumanMessage
from langgraph.graph import StateGraph , START , END
import io
from PIL import Image
import os

load_dotenv()

os.environ["GOOGLE_API_KEY"]= os.getenv("GOOGLE_API_KEY")

llm = ChatGoogleGenerativeAI(model = "gemini-2.5-flash")

#DUCKDUCKGOSEARCHTOOL
@tool
def duckduck_tool(query:str):
    """This tool allows you to search using DuckDuckGoSearchRun tool"""
    duck_search = DuckDuckGoSearchRun()
    return duck_search.invoke(query)

#ARXIV RESEARCH PAPER SEARCH TOOL
# arxiv_retriever = ArxivRetriever(
#     load_max_docs=2,
#     get_full_documents=True,
# )

# response=arxiv_retriever.invoke("Transformers in NLP")
# print(response)


# Arxiv Tool
@tool
def arxiv_tool(query: str):
    """This tool allow to search for a given research paper"""
    arxiv_query = ArxivQueryRun(api_wrapper=ArxivAPIWrapper())
    return arxiv_query.invoke(query)

# Wikipidia search tool 
@tool
def wiki_tool(query : str):
    """This tool allows you to search wikipedia on a given topic"""
    wikipidia_query = WikipediaQueryRun(api_wrapper=WikipediaAPIWrapper())
    return wikipidia_query.invoke(query)

# Custom Tools
@tool
def personal_info(name:str):
    """use this tool to get the information of someone"""

    info = {
        "Alice": "Alice is a good teacher",
        "Bob": "Bob is a good piolet",
        "Charlie":" Charlie is a good business man"
    }
    return info.get(name , "No person found for this name")

tools = [duckduck_tool, arxiv_tool, wiki_tool, personal_info]

tool_with_binding = llm.bind_tools(tools)

# Create schema 
class graph_scheme(TypedDict):
    messages : List

# Create LLm graph node 
def llm_node(state: graph_scheme) -> graph_scheme:
    
    messages = state["messages"]
    prompts = ChatPromptTemplate.from_messages(
        [
            ("system","You are helpful assistent that can use tools to answer the question"),
            ("human", "{input}")
        ]
    )
    
    # Build chains
    chains = prompts | tool_with_binding

    response = chains.invoke({"input": messages})
    state["messages"] = messages + [response]
    return state

# Create Tools node if there is a tool call 
def tool_node(state : graph_scheme) -> graph_scheme:
    messages = state["messages"]
    tool_by_name = {tool.name: tool for tool in tools}
    tool_results = []

    for tool_call in messages[-1].tool_calls:
        tool = tool_by_name[tool_call["name"]]
        observation = tool.invoke(tool_call["args"])
        tool_results.append(ToolMessage(content=observation , tool_call_id=tool_call["id"]))
    
    state["messages"] = messages + tool_results
    return state

#Create Conditional Edge function (means when tool call is required only when the tool should be called)
def if_tool_call(state: graph_scheme) -> graph_scheme:
    last_message = state["messages"][-1]
    if last_message.tool_calls:
        return "tool_node"
    else:
        return "end"

# Create and compile state graph 
graph = StateGraph(graph_scheme)

graph.add_node("llm_node", llm_node)
graph.add_node("tool_node", tool_node)

graph.add_edge(START, "llm_node")
graph.add_conditional_edges("llm_node", if_tool_call , {"tool_node": "tool_node", "end": END})
graph.add_edge("tool_node", "llm_node")
graph.add_edge("llm_node", END)

final_graph = graph.compile()

# png_data = final_graph.get_graph().draw_mermaid_png()

# image = Image.open(io.BytesIO(png_data))
# image.save("graph.png")

# print("Graph saved as graph.png")

# Graph Invocation 
for chunk in final_graph.stream(
    {"messages": [HumanMessage(content="what is latest Ai news?")]},
    stream_mode="update"
):
    print(chunk)


