import os
import asyncio
from langchain_mcp_adapters.client import MultiServerMCPClient

from dotenv import load_dotenv
from sqlalchemy import result_tuple
load_dotenv()

TAVILY_API_KEY = os.getenv('TAVILY_API_KEY')

client = MultiServerMCPClient({
    "tavily":{
        "transport": "streamable_http",
        "url": f"https://mcp.tavily.com/mcp/?tavilyApiKey={TAVILY_API_KEY}"
    }
})

async def get_all_tools():
    tools = await client.get_tools()
    print("\nAvailable MCP Tools:\n")

    for tool in tools:
        print(tool.name)

# tavily_serach_tool = None

async def get_tavily_search_tool():
    tools = await client.get_tools()

    for tool in tools:
        if tool.name ==  'tavily_search':
            return tool

    return None

    

# This function can be used to call the tavily_search tool with a query in backend.py

async def tavily_mcp_search(query:str):
    tavily_search_tool = await get_tavily_search_tool()

    if tavily_search_tool is None:
        raise ValueError("Tavily search tool not found")

    result =await tavily_search_tool.ainvoke({
        "query":query   
    })
    
    return result

