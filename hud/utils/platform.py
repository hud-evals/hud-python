"""Generic HUD platform API client."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Generic, TypeVar, final, overload
from urllib.parse import urlencode

from pydantic import BaseModel, Field

from hud.settings import HudSettings
from hud.utils.exceptions import HudAuthenticationError
from hud.utils.requests import make_request, make_request_sync

T = TypeVar("T")


class Page(BaseModel, Generic[T]):
    """One page of a HUD API listing."""

    items: list[T]
    total: int


@final
class _PlatformSettings(HudSettings):
    api_key: str | None = Field(
        default=None,
        description="API key for authentication with the HUD API",
        validation_alias="HUD_API_KEY",
    )
    api_url: str = Field(
        default="https://api.hud.ai",
        description="Base URL (origin) for the HUD API server",
        validation_alias="HUD_API_URL",
    )
    web_url: str = Field(
        default="https://hud.ai",
        description="Base URL of the HUD web app, used for the links the CLI and job logs print",
        validation_alias="HUD_WEB_URL",
    )
    gateway_url: str = Field(
        default="https://inference.hud.ai",
        description="Base URL for the HUD inference gateway",
        validation_alias="HUD_GATEWAY_URL",
    )
    runtime_url: str = Field(
        default="https://mcp.hud.ai",
        description="Base URL for the HUD runtime tunnel gateway",
        validation_alias="HUD_RUNTIME_URL",
    )
    telemetry_url: str = Field(
        default="https://telemetry.hud.ai/v3/api",
        description="Base URL for HUD telemetry ingestion",
        validation_alias="HUD_TELEMETRY_URL",
    )


@dataclass(frozen=True)
class PlatformClient:
    """Sync/async client for the HUD platform API; HTTP errors raise ``HudRequestError``.

    A call that names a reply type gets the body as that type, and a body that is not one
    raises ``HudReplyError``; a call that names none gets the decoded JSON. ``api_url`` is
    the bare origin; ``api_prefix`` is prepended to every path, so callers pass
    version-free paths such as ``/tasks/upload``. The other URLs locate the platform's
    services: the web app people view its records in, the inference gateway, the runtime
    service that leases deployed environments, and telemetry ingestion. ``api_key`` is
    ``None`` when signed out; ``require_key`` and every request then raise
    ``HudAuthenticationError``.
    """

    api_url: str
    api_key: str | None
    api_prefix: str = "/v2"
    web_url: str = field(kw_only=True)
    gateway_url: str = field(kw_only=True)
    runtime_url: str = field(kw_only=True)
    telemetry_url: str = field(kw_only=True)

    @classmethod
    def from_settings(cls) -> PlatformClient:
        """The platform HUD's settings name, signed in with ``HUD_API_KEY`` when it is set."""
        platform = _PlatformSettings()
        return cls(
            platform.api_url,
            platform.api_key or None,
            web_url=platform.web_url.rstrip("/"),
            gateway_url=platform.gateway_url,
            runtime_url=platform.runtime_url.rstrip("/"),
            telemetry_url=platform.telemetry_url,
        )

    def require_key(self) -> str:
        """``api_key``, or ``HudAuthenticationError`` when signed out."""
        if self.api_key is None:
            raise HudAuthenticationError("HUD_API_KEY is required")
        return self.api_key

    @property
    def base_url(self) -> str:
        """Origin + version prefix, e.g. ``https://api.hud.ai/v2``."""
        return f"{self.api_url.rstrip('/')}{self.api_prefix}"

    def url(self, path: str, params: dict[str, Any] | None = None) -> str:
        url = f"{self.base_url}{path}"
        if params:
            url += "?" + urlencode(params, doseq=True)
        return url

    @overload
    def get(self, path: str, reply: type[T], *, params: dict[str, Any] | None = None) -> T: ...
    @overload
    def get(
        self, path: str, reply: None = None, *, params: dict[str, Any] | None = None
    ) -> Any: ...
    def get(
        self, path: str, reply: type[T] | None = None, *, params: dict[str, Any] | None = None
    ) -> Any:
        return make_request_sync(
            "GET", self.url(path, params), api_key=self.require_key(), reply=reply
        )

    @overload
    def post(self, path: str, reply: type[T], *, json: Any | None = None) -> T: ...
    @overload
    def post(self, path: str, reply: None = None, *, json: Any | None = None) -> Any: ...
    def post(self, path: str, reply: type[T] | None = None, *, json: Any | None = None) -> Any:
        return make_request_sync(
            "POST", self.url(path), json=json, api_key=self.require_key(), reply=reply
        )

    def delete(self, path: str) -> Any:
        return make_request_sync("DELETE", self.url(path), api_key=self.require_key())

    @overload
    async def aget(
        self, path: str, reply: type[T], *, params: dict[str, Any] | None = None
    ) -> T: ...
    @overload
    async def aget(
        self, path: str, reply: None = None, *, params: dict[str, Any] | None = None
    ) -> Any: ...
    async def aget(
        self, path: str, reply: type[T] | None = None, *, params: dict[str, Any] | None = None
    ) -> Any:
        return await make_request(
            "GET", self.url(path, params), api_key=self.require_key(), reply=reply
        )

    @overload
    async def apost(self, path: str, reply: type[T], *, json: Any | None = None) -> T: ...
    @overload
    async def apost(self, path: str, reply: None = None, *, json: Any | None = None) -> Any: ...
    async def apost(
        self, path: str, reply: type[T] | None = None, *, json: Any | None = None
    ) -> Any:
        return await make_request(
            "POST", self.url(path), json=json, api_key=self.require_key(), reply=reply
        )
