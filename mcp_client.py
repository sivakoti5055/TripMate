import os
import asyncio
import sys
from pathlib import Path
from langchain_mcp_adapters.client import MultiServerMCPClient

from dotenv import load_dotenv
from regex import A
from sqlalchemy import result_tuple

load_dotenv()

from config import settings


TAVILY_API_KEY = settings["TAVILY_API_KEY"]
AVIATIONSTACK_API_KEY = settings["AVIATIONSTACK_API_KEY"]
OPENWEATHER_API_KEY = settings["OPENWEATHER_API_KEY"]


PROJECT_DIR = Path(__file__).resolve().parent

client = MultiServerMCPClient({
    "tavily":{
        "transport": "streamable_http",
        "url": f"https://mcp.tavily.com/mcp/?tavilyApiKey={TAVILY_API_KEY}"
    },
     "aviationstack": {
      "transport": "stdio",
      "command": "uvx",
      "args": [
        "aviationstack-mcp"
      ],
      "env": {
        "AVIATION_STACK_API_KEY": AVIATIONSTACK_API_KEY
      }
    },
     "weather": {
    "transport": "stdio",
    "command": sys.executable,
    "args": [
        str(PROJECT_DIR / "custom_weather_mcp_server.py")
    ],
    "env": {
        "OPENWEATHER_API_KEY": OPENWEATHER_API_KEY
    }
}
})


async def get_all_tools():
    tools = await client.get_tools()
    print("\nAvailable MCP Tools:\n")

    for tool in tools:
        print(tool.name)

# Get tools for tavily and aviation stack
search_tool = None
aviation_tools = {}

async def intialize_mcp():
    global search_tool
    global aviation_tools

    if search_tool is not None and aviation_tools:
        return search_tool, aviation_tools  

    tools = await client.get_tools()

    for tool in tools:
        if tool.name ==  'tavily_search':
            search_tool = tool
        else:
            aviation_tools[tool.name] = tool

    return search_tool,aviation_tools


# tavily function call

async def tavily_mcp_search(query:str):
    tavily_search_tool,_ = await intialize_mcp()

    if tavily_search_tool is None:
        raise ValueError("Tavily search tool not found")

    result =await tavily_search_tool.ainvoke({
        "query":query   
    })
    
    return result

async def avication_mcp_call(tool_name:str,tool_args: dict = None):
    _,tools = await intialize_mcp()

    tool = tools.get(tool_name)

    if tool is None:
        raise ValueError(f"Tool not found: {tool_name}")

    if tool_args is None:
        tool_args = {}

    result = await tool.ainvoke(tool_args)

    return result

# Intialize Weather server

weather_tool = None
forecast_tool = None


async def get_weather_server():
    global weather_tool, forecast_tool

    if weather_tool is not None and forecast_tool is not None:
        return weather_tool, forecast_tool

    tools = await client.get_tools()

    for tool in tools:
        if tool.name == "get_current_weather":
            weather_tool = tool

        elif tool.name == "get_forecast":
            forecast_tool = tool

    if weather_tool is None or forecast_tool is None:
        raise RuntimeError(
            "Required weather MCP tools were not found."
        )

    return weather_tool, forecast_tool


async def get_custom_weather_updates(city: str, tool_name: str):
    weather, forecast = await get_weather_server()

    if tool_name == "weather":
        return await weather.ainvoke({"city": city})

    elif tool_name == "forecast":
        return await forecast.ainvoke({"city": city})

    else:
        raise ValueError(f"Unknown weather tool: {tool_name}")




    


