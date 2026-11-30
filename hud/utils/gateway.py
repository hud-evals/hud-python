"""HUD inference gateway: provider clients, and the model catalog they resolve against."""

from __future__ import annotations

import difflib
from datetime import UTC, datetime
from functools import cache
from typing import TYPE_CHECKING, Literal, NamedTuple, TypeAlias

from openai import AsyncOpenAI, DefaultAsyncHttpxClient
from pydantic import BaseModel, Field, field_validator
from pydantic_core import PydanticUseDefault

from hud.settings import HudSettings
from hud.telemetry.context import get_trace_headers
from hud.utils.exceptions import HudAuthenticationError, HudRequestError
from hud.utils.platform import Page, PlatformClient

if TYPE_CHECKING:
    import httpx2


class GatewayProviderInfo(BaseModel):
    name: str | None = None


class GatewayModelInfo(BaseModel):
    id: str
    name: str | None = None
    model_name: str
    sdk_agent_type: str | None = None
    is_trainable: bool = False
    provider: GatewayProviderInfo = Field(default_factory=GatewayProviderInfo)
    created_at: datetime | None = None
    released_at: datetime | None = None
    deprecated_at: datetime | None = None

    @property
    def recency(self) -> datetime:
        """Sort key for "newest first": the model's release, else when it joined the catalog."""
        return self.released_at or self.created_at or datetime.min.replace(tzinfo=UTC)


# The provider APIs the CLI agents reach their models through.
ModelProvider: TypeAlias = Literal["anthropic", "openai"]


async def _inject_trace_id(request: httpx2.Request) -> None:
    """Attach the current trace headers to an outgoing request."""
    request.headers.update(get_trace_headers())


class _ProviderSettings(HudSettings):
    anthropic_api_key: str | None = Field(
        default=None,
        description="API key for Anthropic models",
        validation_alias="ANTHROPIC_API_KEY",
    )
    openai_api_key: str | None = Field(
        default=None,
        description="API key for OpenAI models",
        validation_alias="OPENAI_API_KEY",
    )
    anthropic_base_url: str = Field(
        default="https://api.anthropic.com",
        description="Anthropic API endpoint for calls made with ANTHROPIC_API_KEY",
        validation_alias="ANTHROPIC_BASE_URL",
    )
    openai_base_url: str = Field(
        default="https://api.openai.com/v1",
        description="OpenAI-compatible API endpoint for calls made with OPENAI_API_KEY",
        validation_alias="OPENAI_BASE_URL",
    )

    @field_validator("anthropic_base_url", "openai_base_url", mode="before")
    @classmethod
    def _empty_is_the_default(cls, value: object) -> object:
        if value == "":
            raise PydanticUseDefault
        return value


class ModelRoute(NamedTuple):
    """Where a model call goes and the key it carries; ``gateway`` when that is HUD's."""

    url: str
    key: str
    gateway: bool


def model_route(provider: ModelProvider, *, gateway: bool) -> ModelRoute | None:
    """Where ``provider``'s model calls go: the HUD gateway when ``gateway`` forces it, or
    when the provider has no key of its own and ``HUD_API_KEY`` is set; else the provider's
    own API with its key, or ``None`` when it has none."""
    providers = _ProviderSettings()
    own = {"anthropic": providers.anthropic_api_key, "openai": providers.openai_api_key}[provider]
    platform = PlatformClient.from_settings()
    if gateway or (not own and platform.api_key):
        return ModelRoute(platform.gateway_url, gateway_key(platform), gateway=True)
    if not own:
        return None
    url = {"anthropic": providers.anthropic_base_url, "openai": providers.openai_base_url}
    return ModelRoute(url[provider], own, gateway=False)


def gateway_key(platform: PlatformClient) -> str:
    """The ``HUD_API_KEY`` ``platform``'s gateway takes; raises when it is not set."""
    if not platform.api_key:
        raise HudAuthenticationError("HUD_API_KEY is required for the HUD gateway")
    return platform.api_key


# The gateway answers 503 + Retry-After when a pod is at capacity; the OpenAI and
# Anthropic SDKs wait the header out, but their default of two retries is too few.
GATEWAY_MAX_RETRIES = 6


def build_gateway_client() -> AsyncOpenAI:
    """An OpenAI SDK client pointed at the HUD gateway, with trace headers attached."""
    platform = PlatformClient.from_settings()
    return AsyncOpenAI(
        api_key=gateway_key(platform),
        base_url=platform.gateway_url,
        max_retries=GATEWAY_MAX_RETRIES,
        http_client=DefaultAsyncHttpxClient(
            event_hooks={"request": [_inject_trace_id]},
        ),
    )


def list_gateway_models(platform: PlatformClient | None = None) -> list[GatewayModelInfo]:
    """Models available through the HUD gateway (the whole platform model catalog),
    as seen by ``platform`` (the settings' client when omitted)."""
    return _model_catalog(platform or PlatformClient.from_settings())


@cache
def _model_catalog(platform: PlatformClient) -> list[GatewayModelInfo]:
    models: list[GatewayModelInfo] = []
    while True:
        page = platform.get(
            "/models", Page[GatewayModelInfo], params={"limit": 100, "offset": len(models)}
        )
        models.extend(page.items)
        if len(models) >= page.total:
            return models
        if not page.items:
            raise HudRequestError("Models API returned an empty page before the reported total")


def resolve_gateway_model(model: str, platform: PlatformClient | None = None) -> GatewayModelInfo:
    """The catalog entry for a model id, display name, or slug (case-insensitive;
    a slug's provider prefix is optional)."""
    names = [
        (name, entry)
        for entry in list_gateway_models(platform)
        for name in (
            entry.id,
            entry.name,
            entry.model_name,
            entry.model_name.rsplit("/", 1)[-1],
        )
        if name
    ]
    for name, entry in names:
        if name.lower() == model.lower():
            return entry
    near = difflib.get_close_matches(model, [name for name, _ in names], n=3, cutoff=0.5)
    hint = f" Did you mean: {', '.join(near)}?" if near else " Run `hud models` to list them."
    raise ValueError(f"Model {model!r} not found in the HUD gateway registry.{hint}")
