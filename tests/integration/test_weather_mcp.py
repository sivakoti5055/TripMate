
import asyncio
import json
import os
import sys
from pathlib import Path

import pytest
from dotenv import load_dotenv
from langchain_mcp_adapters.client import MultiServerMCPClient


PROJECT_DIR = Path(__file__).resolve().parents[2]
WEATHER_SERVER = PROJECT_DIR / "custom_weather_mcp_server.py"


async def run_weather_mcp_test(city: str):
    client = MultiServerMCPClient({
        "weather": {
            "transport": "stdio",
            "command": sys.executable,
            "args": [str(WEATHER_SERVER)],
            "env": {
                "OPENWEATHER_API_KEY": os.environ["OPENWEATHER_API_KEY"]
            }
        }
    })

    tools = await client.get_tools()

    tools_by_name = {tool.name: tool for tool in tools}

    # Verify tool discovery
    assert "get_current_weather" in tools_by_name
    assert "get_forecast" in tools_by_name

    # Invoke current weather tool
    weather_result = await tools_by_name[
        "get_current_weather"
    ].ainvoke({"city": city})

    # Convert MCP text response into Python dictionary
    weather_data = json.loads(weather_result[0]["text"])

    assert weather_data["city"]
    assert "temperature_c" in weather_data
    assert "humidity" in weather_data
    assert "condition" in weather_data

    # Invoke forecast tool
    forecast_result = await tools_by_name[
        "get_forecast"
    ].ainvoke({"city": city})

    forecast_data = json.loads(forecast_result[0]["text"])

    assert forecast_data["city"]
    assert isinstance(forecast_data["forecast"], list)
    assert len(forecast_data["forecast"]) > 0

    return weather_data, forecast_data


def test_weather_mcp_integration():
    load_dotenv()

    api_key = os.getenv("OPENWEATHER_API_KEY")

    if not api_key:
        pytest.skip("OPENWEATHER_API_KEY is not configured")

    weather_result, forecast_result = asyncio.run(
        run_weather_mcp_test("Delhi")
    )

    print("Current weather:", weather_result)
    print("Forecast:", forecast_result)
