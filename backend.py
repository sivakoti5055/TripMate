import json
import os
import certifi
from langchain_groq import ChatGroq
from typing import Annotated, Any,TypedDict
import operator
import uuid
from langgraph.graph import StateGraph,START,END
from langchain_core.messages import AIMessage, AIMessage, AnyMessage, HumanMessage, SystemMessage, SystemMessage
from langgraph.checkpoint.postgres import PostgresSaver
from dotenv import load_dotenv
import psycopg
from langgraph.types import Command, interrupt

from tools.flight_tool import search_flights
# from tools.tavily_tool import search
from mcp_client import tavily_mcp_search,avication_mcp_call,get_custom_weather_updates
import asyncio
from config import settings
load_dotenv()

os.environ["SSL_CERT_FILE"] = certifi.where()
os.environ["REQUESTS_CA_BUNDLE"] = certifi.where()

GROQ_API_KEY = settings["GROQ_API_KEY"]

if not GROQ_API_KEY:
    raise ValueError("GROQ_API_KEY is not set in the environment variables.")



def get_database_url():
    DATABASE_URL = settings["DATABASE_URL"]

    if "sslmode=" not in DATABASE_URL:
        if "?" in DATABASE_URL:
            DATABASE_URL += "&sslmode=require"
        else:
            DATABASE_URL += "?sslmode=require"

    return DATABASE_URL


# Create LLM
llm = ChatGroq(api_key=GROQ_API_KEY,model="qwen/qwen3.8-27b",temperature=0,
    max_tokens=700)

#State

class TravelState(TypedDict):
    messages:Annotated[list[AnyMessage], operator.add]
    user_query:str

    #Guardrails+ supervisor state
    guardrail_allowed:bool
    guardrail_reason:str
    selected_agents:list[str]
    trip_constraints:str
    supervisor_reasoning:str


    # Original specialist resulst
    flight_results:str
    hotel_results:str
    itenary_results:str
    weather_results:str
    

    # New Budget and constraints
    budget_results: str
    approval_request: str
    approved: bool
    human_feedback: str
    final_response: str

    # llm_calls: Annotated[int, operator.add]

KNOWN_AGENTS = {
    "flight_agent",
    "hotel_agent",
    "weather_agent",
    "budget_agent",
    "itenary_agent"
}

AGENT_ORDER  = [
    "flight_agent",
    "hotel_agent",
    "weather_agent",
    "budget_agent",
    "itenary_agent",
]


def _llm_text(system_prompt: str, user_prompt: str) -> str:
    response = llm.invoke([
        SystemMessage(content=system_prompt),
        HumanMessage(content=user_prompt)
    ])
    return response.content

def _json_from_llm(text:str)->dict[str,Any]:
    """Exactly parse JSON from LLM output, raise error if not valid JSON"""
    start = text.find("{")
    end = text.rfind("}") 

    if start == -1 or end == -1 or start >= end:
        raise ValueError("No valid JSON object found in the text.")

    return json.loads(text[start:end+1])

def _empty_constraints() -> dict[str, Any]:
    return {
        "destination": "",
        "origin": "",
        "duration": "",
        "budget": "",
        "travel_style": "",
        "special_preferences": [],
    }

def supervisor_agent(state:TravelState):
    user_query = state['user_query']
    # llm_calls = state.get("# llm_calls", 0)

    guardrail_prompt = f"""
     Determine  whether the following request belongs to travel planning or travel
     information. Valid requests can include destinations, flights, hotels, weather,
     budgets, visas, transportation, sightseeing, food, packing, or itineraries.

     Block requests that are not related to travel planning or information, such as
     illegal activities, adult content, or unrelated topics. Do not block a valid travel request merely because 
     some details are missing.

     Returns strict JSON only:
     {{
         "allowed": true,
         "reason": ""
     }}

     user_query: {user_query}
    """

    try:
        guardrail_raw = _llm_text(
                system_prompt="You are the input guardrail for a travel-planning application. "
                    "Return strict JSON only.",
                user_prompt=guardrail_prompt
            )

        guardrail_result = _json_from_llm(guardrail_raw)

        allowed = guardrail_result.get("allowed", True)
        guardrail_reason = str(guardrail_result.get("reason", "")).strip()        
    except Exception as e:
        print(f"Error in guardrail processing: {e}")
        allowed = True
        guardrail_reason = "Guardrail validation fallback allowed the request."

    if not allowed:
        reason = guardrail_reason or (
            "TripMate AI can only help with travel-planning requests. "
            "Please ask about a destination, flight, hotel, weather, budget, "
            "or itinerary."
        )
        return {
            "guardrail_allowed": False,
            "guardrail_reason": reason,
            "selected_agents": [],
            "trip_constraints": _empty_constraints(),
            "supervisor_reasoning": reason,
            "final_response": reason,
            "messages": [
                AIMessage(content=f"Request blocked by guardrail: {reason}")
            ],
        }

    supervisor_prompt = f"""
    You are the supervisor of a multi-agent travel-planning system.
    Choose only the specialist agents needed for the request.

    Available agents:
    - flight_agent: flights, airports, airlines, routes, airfare, or booking advice
    - hotel_agent: hotels, accommodation, neighborhoods, or places to stay
    - weather_agent: weather, climate, season, forecast, or packing advice
    - budget_agent: cost, affordability, price limits, or budget feasibility
    - itenary_agent: creates the integrated travel plan and must always be included

    returns strict JSON only:
    {{
    "selected_agents": ["flight_agent", "hotel_agent", "weather_agent", "budget_agent", "itenary_agent"],
    "trip_constraints": {{
        "destination": "",
        "origin": "",
        "duration": "",
        "budget": "",
        "travel_style": "",
        "special_preferences": []
    }},
    "reasoning": ""
    }}

    user_query: {user_query}
    """

    try:
        supervisor_raw = _llm_text(
            system_prompt="You route work to travel specialist agents.  "
                "Return strict JSON only.",
            user_prompt=supervisor_prompt
        )

        supervisor_result = _json_from_llm(supervisor_raw)

        requested_agents = supervisor_result.get("selected_agents", [])
        trip_constraints = supervisor_result.get("trip_constraints",{})
        reasoning = str(supervisor_result.get("reasoning", "")).strip()

        selected_agents = [
            name for name in AGENT_ORDER 
            if name in requested_agents and name in KNOWN_AGENTS
        ]

        if 'itenary_agent' not in selected_agents:
            selected_agents.append('itenary_agent')

        constraints = _empty_constraints()

        if isinstance(trip_constraints, dict):
            constraints.update(trip_constraints)

    except Exception as e:
        print(f"Error in supervisor processing: {e}")
        selected_agents = AGENT_ORDER.copy()
        constraints = _empty_constraints()
        reasoning = (
            "Supervisor parsing failed, so the original full travel workflow "
            "was selected as a safe fallback."
        )

    return {
        "guardrail_allowed": True,
        "guardrail_reason": guardrail_reason,
        "selected_agents": selected_agents,
        "trip_constraints": constraints,
        "supervisor_reasoning": reasoning,
        "messages": [AIMessage(content="Supervisor created the agent plan.")],
    }


def guardrail_blocked_agent(state: TravelState):
    reason = state.get("guardrail_reason") or state.get("final_response") or "This request was blocked by the travel input guardrail."

    return {    
        "final_response": reason,
        "messages": [AIMessage(content=reason)],
    }


Flight_Agent_prompt = """
You are a flight travel expert. 

user Query
{user_query}

Airport Information
{airport_data}

Airline Information
{airline_data}

Generate:

1. Likely departure airport
2. Likely arrival airport
3. Airlines serving this route
4. Typical flight duration
5. Estimated airfare range
6. Peak season pricing warning
7. Booking advice

Return concise travel guidance.
"""


async def fetch_flight_reference_data():
    airport_data = await avication_mcp_call("list_airports")
    airline_data = await avication_mcp_call("list_airlines")

    return airport_data, airline_data

# Flight Agent

def flight_agent(state:TravelState):
    user_query = state['user_query']

    # airport_data = asyncio.run(avication_mcp_call('list_airports'))

    # airline_data = asyncio.run(avication_mcp_call('list_airlines'))

    airport_data, airline_data = asyncio.run(
        fetch_flight_reference_data()
    )

    prompt = Flight_Agent_prompt.format(
        user_query=user_query,
        airport_data=str(airport_data)[:1000],
        airline_data=str(airline_data)[:1000]
    )

    response = llm.invoke([
            SystemMessage(
                content="You are an expert travel flight planner."
            ),
            HumanMessage(content=prompt)
        ])

    flight_data = response.content

    return {
        "flight_results": flight_data,
        "messages": [
            AIMessage(
                content="Flight recommendations generated"
            )
        ],
    }


# Hotel Agent
def hotel_agent(state:TravelState):
    user_query = state["user_query"]
    # hotel_results = search(user_query)
    hotel_results = asyncio.run(tavily_mcp_search(user_query))
    return {
        "hotel_results": hotel_results,
        "messages": [
            AIMessage(content='Hotel results fetched successfully.'),
        ],
        # "# llm_calls": state.get("# llm_calls", 0) + 1
        }

def extract_destination(query: str):
    prompt = f"""
    Extract only the destination city or country.

    Query:
    {query}

    Return only destination name.
    """

    response = llm.invoke(prompt)

    return response.content.strip()

async def fetch_weather_reports(city: str):
    weather_report = await get_custom_weather_updates(
        city, "weather"
    )

    forecast_report = await get_custom_weather_updates(
        city, "forecast"
    )

    return weather_report, forecast_report

# Weather Agent

def weather_agent(state:TravelState):
    user_query = state["user_query"]

    city = extract_destination(user_query)

    weather_report, forecast_report = asyncio.run(
        fetch_weather_reports(city)
    )

    prompt = f"""
        Act as a weather expert.
        Based on the user's query and the weather information.
    
        user_query: {state['user_query']}
        Destination: {city}

        Weather report: {weather_report}
        Forecast report: {forecast_report}
    
        Form above information prepare the weather and forecast information of the city or place.
    
        """

    
    response = llm.invoke([
        SystemMessage(content="You are an weather expert."),
        HumanMessage(content=prompt)
    ])

    return {
        "weather_results": response.content,
        "messages": [
            response
        ],
        # "# llm_calls": state.get("# llm_calls", 0) + 1
    }

# Budget Agent
def budget_agent(state:TravelState):
    prompt = f"""
    Act as a budget expert and give budget information based on the user's query and the flight, hotel, and itinerary results.

    user_query: {state['user_query']}
    flight_results: {state['flight_results']}
    hotel_results: {state['hotel_results']}
    weather_results: {state['weather_results']}

    Return:
    1. Estimated cost categories
    2. Budget risk areas
    3. Money-saving suggestions
    4. Overall feasibility

    If exact live prices are unavailable, clearly label estimates as approximate.
    """

    response = llm.invoke([
        SystemMessage(content="You are an expert travel budget planner."),      
        HumanMessage(content=prompt)
    ])

    return {
        "budget_results": response.content, 
        "messages": [AIMessage(content="Budget assessment generated.")]
    }
    

#Itenary Agent
def itenary_agent(state:TravelState):
    prompt = f"""
    Create a complete travel itenary.
    Based on the user's query and the flight and hotel results.

    user_query: {state['user_query']}
    flight_results: {state['flight_results']}
    hotel_results: {state['hotel_results']}
    weather_results: {state['weather_results']}
    budget_results: {state['budget_results']}

    Make the itinerary practical, budget-aware, and easy to follow.

    """

    response = llm.invoke([
        SystemMessage(content="You are an expert travel planner."),
        HumanMessage(content=prompt)
    ])

    approval_request = (
        "Please review the generated draft itinerary. Approve it to create the "
        "final polished plan, or provide feedback for revision."
    )

    return {
        "itenary_results": response.content,
        "approval_request": approval_request,
        "messages": 
            [AIMessage(content="Draft itinerary created for human review.")],
    }

def human_approval_agent(state:TravelState):
    review = interrupt(
        {
            'question': "Do you approve this itinerary?",
            'draft_itenary': state.get('itenary_results',""),
            'approval_request': state.get('approval_request',""),
            'selected_agents': state.get('selected_agents',[]),
            'supervisor_reasoning': state.get('supervisor_reasoning',""),
            'expected_response': {
                "approved": True,
                "feedback": "Optional revision feedback",
            }
        }
    )

    approve = bool(review.get("approved", False))
    feedback = str(review.get("feedback", "")).strip()

    return {
        "approved": approve,
        "human_feedback": feedback,
        "messages": [AIMessage(content="Human approval received.")],
    }


# Final Agent

def final_agent(state:TravelState):
    if state.get("approved",False):
         review_instruction = (
            "The user approved the draft. Preserve its decisions while polishing it."
        )
    else:
        review_instruction = f"""
            The user requested a revision. Apply this feedback carefully:
            {state.get('human_feedback', '') or 'Improve the draft before finalizing it.'}
        """
    
    prompt = f"""
    Create a final travel plan.
    Based on the user's query and the flight, hotel, and itinerary results.

    Human Review: {review_instruction}
    User Request: {state['user_query']}
    Supervisor Constraints:{state.get('trip_constraints', {})}
    Flights : {state['flight_results']}
    Hotels : {state['hotel_results']}
    weather : {state['weather_results']}
    Budget Analysis: {state.get('budget_results', '')}
    Itinerary : {state['itenary_results']}

    Make the final travel plan practical, budget-aware, and easy to follow.
    Format the final answer beautifully using these sections:

    1. Trip Summary
    2. Weather Information
    3. Flight Information
    4. Hotel Suggestions
    5. Day-by-Day Itinerary
    6. Estimated Budget
    7. Final Recommendations

    Important:
    - Be clear and practical.
    - Mention that live flight API may not provide ticket prices if pricing is unavailable.
    - Keep the response useful for real travel planning.
     Incorporate the human feedback when revision was requested.

    """

    response = llm.invoke([
        SystemMessage(content="You are an expert travel planner."),
        HumanMessage(content=prompt)
    ])

    return {
        "messages": [
            response
        ],
    }

ROUTE_MAP = {
"guardrail_blocked": "guardrail_blocked",
"flight_agent": "flight_agent",
"hotel_agent": "hotel_agent",
"weather_agent": "weather_agent",
"budget_agent": "budget_agent",
"itenary_agent": "itenary_agent",
}

def _selected_agents(state: TravelState):
    selected =  state.get("selected_agents", [])
    return [agent for agent in AGENT_ORDER if agent in selected]

def route_from_supervisor(state: TravelState):
    if not state.get("guardrail_allowed", True):
        return "guardrail_blocked"

    selected_agents = _selected_agents(state)

    return selected_agents[0] if selected_agents else "itenary_agent"

def route_after_agent(current_agent: str):
    def route(state: TravelState) -> str:
        selected = _selected_agents(state)
        current_index = AGENT_ORDER.index(current_agent)

        for next_agent in AGENT_ORDER[current_index + 1 :]:
            if next_agent in selected:
                return next_agent

        return "itenary_agent"

    return route




# Build Graph

graph = StateGraph(TravelState)

graph.add_node("supervisor", supervisor_agent)
graph.add_node("guardrail_blocked", guardrail_blocked_agent)
graph.add_node('flight_agent', flight_agent)
graph.add_node('hotel_agent', hotel_agent)
graph.add_node('weather_agent',weather_agent)
graph.add_node('budget_agent',budget_agent)
graph.add_node('itenary_agent', itenary_agent)
graph.add_node("human_approval", human_approval_agent)
graph.add_node('final_agent', final_agent)

graph.add_edge(START,"supervisor")
graph.add_conditional_edges("supervisor",route_from_supervisor,ROUTE_MAP)
graph.add_conditional_edges("flight_agent",route_after_agent("flight_agent",),ROUTE_MAP)
graph.add_conditional_edges("hotel_agent",route_after_agent("hotel_agent"),ROUTE_MAP)
graph.add_conditional_edges("weather_agent",route_after_agent("weather_agent"),ROUTE_MAP)
graph.add_conditional_edges("budget_agent",route_after_agent("budget_agent"),ROUTE_MAP)
# graph.add_conditional_edges("itenary_agent",route_after_agent("itenary_agent"),ROUTE_MAP)
graph.add_edge("itenary_agent","human_approval")
graph.add_edge("human_approval","final_agent")
graph.add_edge("final_agent",END)
graph.add_edge("guardrail_blocked",END)



# PostGre SQl Checkpointer
Database_URL = get_database_url()

_conn = psycopg.connect(Database_URL, autocommit=True,row_factory=psycopg.rows.dict_row)

checkpointer = PostgresSaver(_conn)
checkpointer.setup()

travel_graph = graph.compile(checkpointer=checkpointer)

# Function for Fast API

def run_travel_agent(user_input:str,thread_id:str | None=None):
    if not thread_id:
        thread_id = f"user_{uuid.uuid4().hex}"

    config = {
        "configurable":{
            'thread_id':thread_id
        }
    }

    result = travel_graph.invoke(
        {
            "messages": [HumanMessage(content=user_input)],
            "user_query": user_input,
            "guardrail_allowed": True,
            "guardrail_reason": "",
            "selected_agents": [],
            "trip_constraints": _empty_constraints(),
            "supervisor_reasoning": "",
            "flight_results": "",
            "hotel_results": "",
            "weather_results": "",
            "budget_results": "",
            "itenary_results":"",
            "approval_request": "",
            "approved": False,
            "human_feedback": "",
            "final_response": "",
        },
        config = config
    )

    return _serialize_result(result, thread_id)

def _serialize_result( result: dict[str, Any],
    thread_id: str,
) -> dict[str, Any]:

    messages = result.get("messages", [])
    last_message = messages[-1].content if messages else ""
    answer = result.get("final_response") or last_message
    interrupt_payload = _interrupt_payload(result)

    if interrupt_payload:
        answer = interrupt_payload.get("draft_itenary") or result.get(
            "itinerary", ""
        )

    return {
        "thread_id": thread_id,
        "answer": answer,
        "requires_approval": interrupt_payload is not None,
        "approval_request": (
            interrupt_payload.get("approval_request", "")
            if interrupt_payload
            else result.get("approval_request", "")
        ),
        "flight_results": result.get("flight_results", ""),
        "hotel_results": result.get("hotel_results", ""),
        "weather_results": result.get("weather_results", ""),
        "budget_results": result.get("budget_results", ""),
        "itinerary": (
            interrupt_payload.get("draft_itenary", "")
            if interrupt_payload
            else result.get("itenary_results", "")
        ),
        "selected_agents": result.get("selected_agents", []),
        "trip_constraints": result.get("trip_constraints", {}),
        "supervisor_reasoning": result.get("supervisor_reasoning", ""),
        "guardrail_allowed": result.get("guardrail_allowed", True),
        "guardrail_reason": result.get("guardrail_reason", ""),
        "approved": result.get("approved"),
        "human_feedback": result.get("human_feedback", ""),
    }

def _interrupt_payload(result: dict[str, Any]) -> dict[str, Any] | None:
    interrupt = result.get("__interrupt__",[])

    if not interrupt:
        return None

    first_interrupt = interrupt[0]

    payload = getattr(first_interrupt, "value", first_interrupt)

    return payload if isinstance(payload, dict) else {"value": payload}

def resume_travel_graph(thread_id: str, feedback: str, approved: bool):
    if not thread_id:
        raise ValueError("thread_id is required to resume the travel graph.")

    config = {
        "configurable": {
            "thread_id": thread_id
        }
    }

    result = travel_graph.invoke(
        Command(
            resume={
                "approved": approved,
                "feedback": feedback.strip()
            }
        ),
        config=config
    )

    return _serialize_result(result, thread_id)



