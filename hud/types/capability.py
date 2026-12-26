from __future__ import annotations

from typing import cast

from pydantic import AnyUrl, BaseModel, ConfigDict, Field, field_validator


class Capability(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid", hide_input_in_errors=True)

    name: str
    protocol: str
    url: AnyUrl
    env_url: AnyUrl = Field(default_factory=lambda data: data["url"])
    observations: dict[str, str] = Field(default_factory=dict)

    @field_validator("url")
    @classmethod
    def _has_host_and_port(cls, url: AnyUrl) -> AnyUrl:
        if not (url.host and url.port):
            raise ValueError(f"needs a host and port, like 'ssh://127.0.0.1:22'; got '{url}'")
        return url

    @property
    def address(self) -> tuple[str, int]:
        """The host and port to dial."""
        return cast("str", self.url.host).strip("[]"), cast("int", self.url.port)


class Action(BaseModel):
    """One thing done through a capability; each protocol's own subclasses type the rest."""

    model_config = ConfigDict(extra="allow", frozen=True)

    protocol: str
    capability: str | None = None
