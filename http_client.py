
import logging
import requests

from tenacity import (
    retry,
    retry_if_exception,
    stop_after_attempt,
    wait_exponential,
    before_sleep_log,
)


logger = logging.getLogger(__name__)

RETRYABLE_STATUS_CODES = {
    429, 500, 502, 503, 504
}


def is_retryable_error(error: Exception) -> bool:

    # Do not retry SSL certificate errors.
    if isinstance(error, requests.exceptions.SSLError):
        return False

    # Retry network connection and timeout failures.
    if isinstance(
        error,
        (
            requests.exceptions.Timeout,
            requests.exceptions.ConnectionError,
        ),
    ):
        return True

    # Retry only selected HTTP status codes.
    if isinstance(error, requests.exceptions.HTTPError):

        response = error.response

        return (
            response is not None
            and response.status_code in RETRYABLE_STATUS_CODES
        )

    return False


@retry(
    retry=retry_if_exception(is_retryable_error),
    wait=wait_exponential(
        multiplier=1,
        min=1,
        max=4
    ),
    stop=stop_after_attempt(3),
    before_sleep=before_sleep_log(
        logger,
        logging.WARNING
    ),
    reraise=True,
)
def get_with_retry(url: str, **kwargs):

    response = requests.get(
        url,
        **kwargs
    )

    response.raise_for_status()

    return response
