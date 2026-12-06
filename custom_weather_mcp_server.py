import os 
from mcp.server.fastmcp import FastMCP
import requests
from http_client import get_with_retry
from dotenv import load_dotenv
load_dotenv()

OPENWEATHER_API_KEY = os.getenv('OPENWEATHER_API_KEY')

mcp = FastMCP("Weather MCP Server")

# Timeout configuration
CONNECT_TIMEOUT = 3.05
READ_TIMEOUT = 10

REQUEST_TIMEOUT = (CONNECT_TIMEOUT, READ_TIMEOUT)

@mcp.tool()
def get_current_weather(city:str):
    response = get_with_retry(
        "https://api.openweathermap.org/data/2.5/weather",
        params={
            "q": city,
            "appid": OPENWEATHER_API_KEY,
            "units": "metric"
        },
        timeout=REQUEST_TIMEOUT
    )

     # Raise an exception for HTTP 4xx/5xx responses
    response.raise_for_status()

    data = response.json()

    return {
        "city": data["name"],
        "temperature_c": data["main"]["temp"],
        "feels_like_c": data["main"]["feels_like"],
        "humidity": data["main"]["humidity"],
        "condition": data["weather"][0]["description"],
        "wind_speed": data["wind"]["speed"]
    }

@mcp.tool()
def get_forecast(city: str):

    url = (
        "https://api.openweathermap.org/data/2.5/forecast"
    )

    params = {
        "q": city,
        "appid": OPENWEATHER_API_KEY,
        "units": "metric"
    }

    response = get_with_retry(
        url,
        params=params,
        timeout=REQUEST_TIMEOUT
    )

    response.raise_for_status()

    data = response.json()

    forecast = []

    # Return first 5 forecast entries
    for item in data["list"][:5]:

        forecast.append(
            {
                "datetime": item["dt_txt"],
                "temperature": item["main"]["temp"],
                "weather": item["weather"][0]["description"]
            }
        )

    return {
        "city": city,
        "forecast": forecast
    }


if __name__ == "__main__":
    mcp.run()


