
import json
import backend


def test_supervisor_selection_and_workflow_routing(monkeypatch):

    # Mock the two LLM responses:
    # 1. Input guardrail response
    # 2. Supervisor response
    mock_responses = [
        json.dumps({
            "allowed": True,
            "reason": ""
        }),
        json.dumps({
            "selected_agents": [
                "flight_agent",
                "hotel_agent",
                "weather_agent",
                "budget_agent",
                "unknown_agent"
            ],
            "trip_constraints": {
                "origin": "Hyderabad",
                "destination": "Delhi",
                "duration": "3 days",
                "budget": "25000"
            },
            "reasoning": "Complete travel plan required."
        })
    ]

    monkeypatch.setattr(
        backend,
        "_llm_text",
        lambda **kwargs: mock_responses.pop(0)
    )

    # Execute supervisor
    result = backend.supervisor_agent({
        "user_query": "Plan a 3-day trip from Hyderabad to Delhi"
    })

    # Verify agent selection
    expected_agents = [
        "flight_agent",
        "hotel_agent",
        "weather_agent",
        "budget_agent",
        "itenary_agent"
    ]

    assert result["selected_agents"] == expected_agents
    assert "unknown_agent" not in result["selected_agents"]

    # Verify routing order
    state = {
        "selected_agents": result["selected_agents"],
        "guardrail_allowed": True
    }

    assert backend.route_from_supervisor(state) == "flight_agent"

    assert (
        backend.route_after_agent("flight_agent")(state)
        == "hotel_agent"
    )

    assert (
        backend.route_after_agent("weather_agent")(state)
        == "budget_agent"
    )

    assert (
        backend.route_after_agent("budget_agent")(state)
        == "itenary_agent"
    )
