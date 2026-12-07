
import pytest
from unittest.mock import Mock

import backend


# Test 1: Parameterized destination extraction
@pytest.mark.parametrize(
    "query, llm_output, expected",
    [
        ("Trip from Hyderabad to Delhi", " Delhi ", "Delhi"),
        ("I want to visit Singapore", "Singapore", "Singapore"),
        ("Plan a holiday in Goa", " Goa ", "Goa"),
        ("I want to visit Mumbai", "Mumbai", "Mumbai"),
    ],
)
def test_extract_destination(
    monkeypatch, query, llm_output, expected
):
    fake_response = Mock()
    fake_response.content = llm_output

    fake_llm = Mock()
    fake_llm.invoke.return_value = fake_response

    monkeypatch.setattr(backend, "llm", fake_llm)

    result = backend.extract_destination(query)

    assert result == expected
    fake_llm.invoke.assert_called_once()

    prompt = fake_llm.invoke.call_args.args[0]
    assert query in prompt


# Test 2: LLM failure
def test_extract_destination_llm_failure(monkeypatch):
    fake_llm = Mock()
    fake_llm.invoke.side_effect = RuntimeError(
        "Groq API unavailable"
    )

    monkeypatch.setattr(backend, "llm", fake_llm)

    with pytest.raises(
        RuntimeError, match="Groq API unavailable"
    ):
        backend.extract_destination("Plan a trip to Delhi")


# Test 3: Empty LLM response
def test_extract_destination_empty_response(monkeypatch):
    fake_response = Mock()
    fake_response.content = "   "

    fake_llm = Mock()
    fake_llm.invoke.return_value = fake_response

    monkeypatch.setattr(backend, "llm", fake_llm)

    result = backend.extract_destination(
        "Plan a trip to Delhi"
    )

    assert result == ""
