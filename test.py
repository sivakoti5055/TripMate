from mcp_client import get_all_tools,get_weather_server,get_custom_weather_updates
import asyncio

if __name__ == '__main__':
    asyncio.run(get_custom_weather_updates('hyderabad','forecast'))