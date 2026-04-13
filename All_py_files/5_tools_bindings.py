from langchain_google_genai import ChatGoogleGenerativeAI
from dotenv import load_dotenv
from langchain_community.tools import DuckDuckGoSearchRun
from langchain_community.retrievers import ArxivRetriever
from langchain_community.tools import ArxivQueryRun
from langchain_community.utilities import ArxivAPIWrapper
from langchain_community.tools import WikipediaQueryRun
from langchain_community.utilities import WikipediaAPIWrapper
from langchain.tools import tool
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

response = tool_with_binding.invoke("give me some information about Alice")
print(response.tool_calls)