
import requests
from unittest.mock import patch

from http_client import get_with_retry


def make_response(status_code):
    response = requests.Response()
    response.status_code = status_code
    response.url = "https://example.com"
    response._content = b'{"error": "test"}'
    return response


def test_401_not_retried():

    with patch("http_client.requests.get") as mock_get:

        mock_get.return_value = make_response(401)

        try:
            get_with_retry(
                "https://example.com",
                timeout=(3, 5)
            )
        except requests.exceptions.HTTPError:
            pass

        assert mock_get.call_count == 1

        print("SUCCESS: HTTP 401 was not retried.")



def test_503_stops_after_three_attempts():

    with patch("http_client.requests.get") as mock_get:

        mock_get.side_effect = [
            make_response(503),
            make_response(503),
            make_response(503),
        ]

        try:
            get_with_retry(
                "https://example.com",
                timeout=(3, 5)
            )
        except requests.exceptions.HTTPError:
            pass

        assert mock_get.call_count == 3

        print("SUCCESS: HTTP 503 stopped after 3 attempts.")


if __name__ == "__main__":
    # test_retry_success()
    test_401_not_retried()
    test_503_stops_after_three_attempts()