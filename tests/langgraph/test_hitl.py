
from typing import Any
import pytest
from types import SimpleNamespace
import backend
from langgraph.graph import StateGraph, START, END
from langgraph.checkpoint.memory import MemorySaver
from langgraph.types import Command


@pytest.mark.parametrize(
    "approved, feedback, expected_text",
    [
        (True, "", "The user approved the draft"),
        (False, "Reduce hotel cost", "Reduce hotel cost"),
    ],
)
def test_human_approval_and_resume(
    monkeypatch,
    approved,
    feedback,
    expected_text,
):
    captured_prompts = []

    # Mock Groq response
    def fake_llm_invoke(messages):
        captured_prompts.append(messages[-1].content)
        return backend.AIMessage(content="Final travel plan generated")

    monkeypatch.setattr(
    backend,
    "llm",
    SimpleNamespace(invoke=fake_llm_invoke)
)

    # Build a small graph using TripMate's actual HITL nodes
    test_graph = StateGraph(backend.TravelState)

    test_graph.add_node("human_approval", backend.human_approval_agent)
    test_graph.add_node("final_agent", backend.final_agent)

    test_graph.add_edge(START, "human_approval")
    test_graph.add_edge("human_approval", "final_agent")
    test_graph.add_edge("final_agent", END)

    graph = test_graph.compile(checkpointer=MemorySaver())

    config = {
        "configurable": {
            "thread_id": f"hitl-test-{approved}"
        }
    }

    initial_state = {
        "messages": [],
        "user_query": "Plan a trip to Delhi",
        "flight_results": "Flight details",
        "hotel_results": "Hotel details",
        "weather_results": "Weather details",
        "budget_results": "Budget details",
        "itenary_results": "Delhi travel itinerary",
        "approval_request": "Please review the itinerary",
        "selected_agents": ["flight_agent", "hotel_agent"],
        "supervisor_reasoning": "Complete travel plan",
        "trip_constraints": {},
        "approved": False,
        "human_feedback": "",
    }

    # First execution: graph should pause
    paused_result = graph.invoke(initial_state, config=config)

    assert "__interrupt__" in paused_result
    assert len(paused_result["__interrupt__"]) == 1

    # Resume the same thread with the user's decision
    resumed_result = graph.invoke(
        Command(
            resume={
                "approved": approved,
                "feedback": feedback,
            }
        ),
        config=config,
    )

    # Verify approval state and feedback
    assert resumed_result["approved"] == approved
    assert resumed_result["human_feedback"] == feedback

    # Verify final agent received the correct instruction
    assert expected_text in captured_prompts[-1]
    assert resumed_result["messages"][-1].content == (
        "Final travel plan generated"
    )
