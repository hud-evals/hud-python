from __future__ import annotations

import contextlib
from typing import TYPE_CHECKING, Any

from hud.types.trace import Failure

if TYPE_CHECKING:
    from typing import Self

    import httpx2


class HudError(Exception):
    """Base class for HUD API, credential and control-channel errors."""

    def __init__(self, message: str = "", response_json: dict[str, Any] | None = None) -> None:
        super().__init__(message)
        self.message = message
        self.response_json = response_json
        self.failure = _envelope_failure(response_json)

    def __str__(self) -> str:
        if self.response_json:
            prefix = f"{self.message} | " if self.message else ""
            return f"{prefix}Response: {self.response_json}"
        return self.message


def _envelope_failure(body: dict[str, Any] | None) -> Failure | None:
    match body:
        case {"error": str(code), "source": "user" | "platform" | "provider" as source} if code:
            return Failure.model_validate({"code": code, "source": source})
    return None


class HudRequestError(HudError):
    def __init__(
        self,
        message: str,
        status_code: int | None = None,
        response_text: str | None = None,
        response_json: dict[str, Any] | None = None,
        response_headers: dict[str, str] | None = None,
        *,
        url: str | None = None,
    ) -> None:
        self.status_code = status_code
        self.url = url
        self.response_text = response_text
        self.response_headers = response_headers
        super().__init__(message, response_json)

    def __str__(self) -> str:
        parts = [self.message]

        if self.url:
            parts.append(f"URL: {self.url}")

        if self.status_code:
            parts.append(f"Status: {self.status_code}")

        if self.response_text:
            parts.append(f"Response Text: {self.response_text}")

        if self.response_json:
            parts.append(f"Response JSON: {self.response_json}")

        if self.response_headers:
            parts.append(f"Headers: {self.response_headers}")

        return " | ".join(parts)

    @classmethod
    def from_httpx_error(cls, error: httpx2.HTTPStatusError, context: str = "") -> Self:
        """Build from an httpx status error, the message prefixed with ``context``."""
        response = error.response
        status_code = response.status_code
        response_text = response.text
        response_headers = dict(response.headers)

        response_json = None
        message = f"Request failed with status {status_code}"
        with contextlib.suppress(ValueError):
            response_json = response.json()
        if isinstance(response_json, dict):
            if detail := response_json.get("detail"):
                message = f"Request failed: {detail}"
            elif len(response_json) <= 5:
                message += f" - JSON response: {response_json}"

        if context:
            message = f"{context}: {message}"
        return cls(
            message=message,
            status_code=status_code,
            response_text=response_text,
            response_json=response_json,
            response_headers=response_headers,
            url=str(response.url),
        )


class HudReplyError(HudRequestError):
    """The HUD API answered a request with a body this client cannot read."""


class HudAuthenticationError(HudError):
    """Missing or invalid HUD API key."""


class HudTimeoutError(HudError): ...


class HudNetworkError(HudError): ...


class HudDeprecationWarning(FutureWarning):
    """The HUD API deprecated a route this client calls."""
