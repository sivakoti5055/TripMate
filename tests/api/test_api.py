
from fastapi.testclient import TestClient

from app import app


client = TestClient(app)


def test_health_endpoint():

    # Act: send GET request
    response = client.get("/health")

    # Assert: verify HTTP response
    assert response.status_code == 200

    # Verify response body
    data = response.json()

    assert data["status"] == "ok"

    assert data["message"] == "TripMate AI API is running"

    assert "supervisor_agent" in data["features"]
    assert "input_guardrail" in data["features"]
    assert "human_in_the_loop" in data["features"]
