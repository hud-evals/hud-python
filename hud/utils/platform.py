from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, final, overload
from urllib.parse import urlencode

from pydantic import BaseModel, Field
from pydantic_settings import BaseSettings

from hud.utils.exceptions import HudAuthenticationError, HudRequestError
from hud.utils.requests import make_request, make_request_sync


class Page[T](BaseModel):
    items: list[T]
    total: int


@final
class _PlatformSettings(BaseSettings):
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
    api_url: str
    api_key: str | None
    api_prefix: str = "/v2"
    web_url: str = field(kw_only=True)
    gateway_url: str = field(kw_only=True)
    runtime_url: str = field(kw_only=True)
    telemetry_url: str = field(kw_only=True)

    @classmethod
    def from_settings(cls) -> PlatformClient:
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
        if self.api_key is None:
            raise HudAuthenticationError("HUD_API_KEY is required")
        return self.api_key

    @property
    def base_url(self) -> str:
        return f"{self.api_url.rstrip('/')}{self.api_prefix}"

    def url(self, path: str, params: dict[str, Any] | None = None) -> str:
        url = f"{self.base_url}{path}"
        if params:
            url += "?" + urlencode(params, doseq=True)
        return url

    @overload
    def get[T](self, path: str, reply: type[T], *, params: dict[str, Any] | None = None) -> T: ...
    @overload
    def get(
        self, path: str, reply: None = None, *, params: dict[str, Any] | None = None
    ) -> Any: ...
    def get[T](
        self, path: str, reply: type[T] | None = None, *, params: dict[str, Any] | None = None
    ) -> Any:
        return make_request_sync(
            "GET", self.url(path, params), api_key=self.require_key(), reply=reply
        )

    def get_all[T](self, path: str, reply: type[Page[T]], *, limit: int) -> list[T]:
        """Every item of a paged route."""
        items: list[T] = []
        while True:
            page = self.get(path, reply, params={"limit": limit, "offset": len(items)})
            items.extend(page.items)
            if len(items) >= page.total:
                return items
            if not page.items:
                raise HudRequestError(f"{path} returned an empty page before the reported total")

    @overload
    def post[T](self, path: str, reply: type[T], *, json: Any | None = None) -> T: ...
    @overload
    def post(self, path: str, reply: None = None, *, json: Any | None = None) -> Any: ...
    def post[T](self, path: str, reply: type[T] | None = None, *, json: Any | None = None) -> Any:
        return make_request_sync(
            "POST", self.url(path), json=json, api_key=self.require_key(), reply=reply
        )

    def delete(self, path: str) -> Any:
        return make_request_sync("DELETE", self.url(path), api_key=self.require_key())

    @overload
    async def aget[T](
        self, path: str, reply: type[T], *, params: dict[str, Any] | None = None
    ) -> T: ...
    @overload
    async def aget(
        self, path: str, reply: None = None, *, params: dict[str, Any] | None = None
    ) -> Any: ...
    async def aget[T](
        self, path: str, reply: type[T] | None = None, *, params: dict[str, Any] | None = None
    ) -> Any:
        return await make_request(
            "GET", self.url(path, params), api_key=self.require_key(), reply=reply
        )

    async def aget_all[T](self, path: str, reply: type[Page[T]], *, limit: int) -> list[T]:
        """The async form of ``get_all``."""
        items: list[T] = []
        while True:
            page = await self.aget(path, reply, params={"limit": limit, "offset": len(items)})
            items.extend(page.items)
            if len(items) >= page.total:
                return items
            if not page.items:
                raise HudRequestError(f"{path} returned an empty page before the reported total")

    @overload
    async def apost[T](self, path: str, reply: type[T], *, json: Any | None = None) -> T: ...
    @overload
    async def apost(self, path: str, reply: None = None, *, json: Any | None = None) -> Any: ...
    async def apost[T](
        self, path: str, reply: type[T] | None = None, *, json: Any | None = None
    ) -> Any:
        return await make_request(
            "POST", self.url(path), json=json, api_key=self.require_key(), reply=reply
        )
