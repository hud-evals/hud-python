from __future__ import annotations

import asyncio
import uuid
import warnings
from typing import TYPE_CHECKING, Annotated, Any, final

import httpx2
from pydantic import AfterValidator, BaseModel, Field, TypeAdapter
from pydantic_settings import BaseSettings, SettingsConfigDict

from hud.utils.exceptions import (
    HudAuthenticationError,
    HudDeprecationWarning,
    HudNetworkError,
    HudReplyError,
    HudRequestError,
    HudTimeoutError,
)

if TYPE_CHECKING:
    from collections.abc import Mapping
    from typing import Self

_RETRY_STATUS_CODES = (429, 500, 502, 503, 504)
_RETRY_DELAYS = (0.5, 1.0, 2.0, 4.0)
_MAX_RETRY_AFTER_SECONDS = 30.0

_BaseUrl = Annotated[str, AfterValidator(lambda url: url.rstrip("/"))]


class Page[T](BaseModel):
    items: list[T]
    total: int


@final
class PlatformSettings(BaseSettings):
    """Where the HUD platform's services are, and the caller's API key."""

    model_config = SettingsConfigDict(env_ignore_empty=True, populate_by_name=True)

    api_key: str | None = Field(
        default=None,
        description="API key for authentication with the HUD API",
        validation_alias="HUD_API_KEY",
    )
    api_url: _BaseUrl = Field(
        default="https://api.hud.ai",
        description="Base URL (origin) for the HUD API server",
        validation_alias="HUD_API_URL",
    )
    web_url: _BaseUrl = Field(
        default="https://hud.ai",
        description="Base URL of the HUD web app, used for the links the CLI and job logs print",
        validation_alias="HUD_WEB_URL",
    )
    gateway_url: _BaseUrl = Field(
        default="https://inference.hud.ai",
        description="Base URL for the HUD inference gateway",
        validation_alias="HUD_GATEWAY_URL",
    )
    runtime_url: _BaseUrl = Field(
        default="https://mcp.hud.ai",
        description="Base URL for the HUD runtime tunnel gateway",
        validation_alias="HUD_RUNTIME_URL",
    )
    telemetry_url: _BaseUrl = Field(
        default="https://telemetry.hud.ai/v3/api",
        description="Base URL for HUD telemetry ingestion",
        validation_alias="HUD_TELEMETRY_URL",
    )

    def require_key(self) -> str:
        if self.api_key is None:
            raise HudAuthenticationError("HUD_API_KEY is required")
        return self.api_key


_announced_deprecations: set[tuple[str | None, ...]] = set()


def _warn_if_deprecated(response: httpx2.Response) -> None:
    notice = tuple(response.headers.get(name) for name in ("Deprecation", "Sunset", "Link"))
    if notice[0] is None or notice in _announced_deprecations:
        return
    _announced_deprecations.add(notice)
    details = {
        "it stops being served on": response.headers.get("Sunset"),
        "its replacement is": response.links.get("successor-version", {}).get("url"),
        "see": response.links.get("deprecation", {}).get("url"),
    }
    warnings.warn(
        f"{response.request.method} {response.url.path} is deprecated by the HUD API"
        + "".join(f"; {label} {value}" for label, value in details.items() if value)
        + ". If a hud command printed this, upgrade hud.",
        HudDeprecationWarning,
        stacklevel=3,
    )


@final
class PlatformClient:
    """Requests to the HUD platform with the caller's key, retried while it is unavailable."""

    def __init__(
        self, settings: PlatformSettings | None = None, *, http: httpx2.AsyncClient | None = None
    ) -> None:
        self.settings = settings or PlatformSettings()
        self._owns_http = http is None
        self.http = http or httpx2.AsyncClient(
            timeout=600.0,
            limits=httpx2.Limits(
                max_connections=1000, max_keepalive_connections=1000, keepalive_expiry=10.0
            ),
        )

    async def __aenter__(self) -> Self:
        return self

    async def __aexit__(self, *exc: object) -> None:
        if self._owns_http:
            await self.http.aclose()

    def url(self, path: str) -> str:
        """The URL of an API path, or ``path`` itself when it is one of a HUD service."""
        if path.startswith("/"):
            return f"{self.settings.api_url}/v2{path}"
        services = (f"{self.settings.runtime_url}/", f"{self.settings.telemetry_url}/")
        if not path.startswith(services):
            raise ValueError(f"{path!r} is not a HUD service, so it is not sent the HUD API key")
        return path

    async def get[T](
        self, path: str, reply: type[T], *, params: Mapping[str, Any] | None = None
    ) -> T:
        return await self._send("GET", path, reply, params=params)

    async def get_all[T](self, path: str, reply: type[Page[T]], *, limit: int) -> list[T]:
        """Every item of a paged route."""
        items: list[T] = []
        while True:
            page = await self.get(path, reply, params={"limit": limit, "offset": len(items)})
            items.extend(page.items)
            if len(items) >= page.total:
                return items
            if not page.items:
                raise HudRequestError(f"{path} returned an empty page before the reported total")

    async def post[T](
        self, path: str, reply: type[T], *, json: Any = None, retry: bool = True
    ) -> T:
        """Send a write; ``retry=False`` for one that repeating would do twice."""
        return await self._send("POST", path, reply, json=json, retry=retry)

    async def delete(self, path: str) -> None:
        await self._send("DELETE", path, object)

    async def _send[T](
        self,
        method: str,
        path: str,
        reply: type[T],
        *,
        params: Mapping[str, Any] | None = None,
        json: Any = None,
        retry: bool = True,
    ) -> T:
        headers = {"Authorization": f"Bearer {self.settings.require_key()}"}
        if method == "POST":
            headers["Idempotency-Key"] = str(uuid.uuid4())
        request = self.http.build_request(
            method, self.url(path), headers=headers, params=params, json=json
        )
        try:
            send = self._send_with_retries if retry else self.http.send
            response = await send(request)
            _warn_if_deprecated(response)
            response.raise_for_status()
        except httpx2.TimeoutException as e:
            raise HudTimeoutError(f"Request timed out: {e}") from None
        except httpx2.RequestError as e:
            raise HudNetworkError(f"Network error: {e}") from None
        except httpx2.HTTPStatusError as e:
            raise HudRequestError.from_httpx_error(e) from None
        try:
            return TypeAdapter(reply).validate_python(response.json() if response.content else {})
        except ValueError as e:
            raise HudReplyError(
                f"The HUD API sent a reply hud cannot read: {e}",
                response.status_code,
                url=str(response.url),
            ) from e

    async def _send_with_retries(self, request: httpx2.Request) -> httpx2.Response:
        for delay in _RETRY_DELAYS:
            wait = delay
            try:
                response = await self.http.send(request)
            except (httpx2.WriteTimeout, httpx2.ReadTimeout):
                raise
            except httpx2.RequestError:
                pass
            else:
                advised = response.headers.get("Retry-After", "")
                in_progress = response.status_code == 409 and advised
                if not (response.status_code in _RETRY_STATUS_CODES or in_progress):
                    return response
                if advised.isdecimal():
                    wait = min(float(advised), _MAX_RETRY_AFTER_SECONDS)
            await asyncio.sleep(wait)
        return await self.http.send(request)
