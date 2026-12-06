
class TripMateError(Exception):
    """Base exception for expected TripMate application failures."""


class ExternalServiceError(TripMateError):
    """An external service failed to provide a valid response."""

    def __init__(
        self,
        service: str,
        message: str,
        status_code: int = 502,
    ):
        super().__init__(message)
        self.service = service
        self.status_code = status_code
        self.public_message = message


class ExternalServiceTimeout(ExternalServiceError):
    """An external service did not respond within the allowed time."""

    def __init__(self, service: str):
        super().__init__(
            service=service,
            message=f"{service} service timed out. Please try again.",
            status_code=504,
        )


class ExternalServiceUnavailable(ExternalServiceError):
    """An external service could not be reached."""

    def __init__(self, service: str):
        super().__init__(
            service=service,
            message=f"{service} service is temporarily unavailable.",
            status_code=503,
        )
