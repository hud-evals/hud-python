from __future__ import annotations

import os
import re
import sys
from typing import TYPE_CHECKING, Any, Generic, Literal, final
from urllib.parse import urlsplit, urlunsplit

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_serializer
from pydantic.dataclasses import dataclass as pydantic_dataclass
from typing_extensions import TypeVar

from .trace import PromptMessage, TextContent

if TYPE_CHECKING:
    from collections.abc import Sequence

ClientT_co = TypeVar("ClientT_co", covariant=True, default=Any)


def _normalize_url(url: str, *, default_scheme: str, default_port: int | None) -> str:
    s = url if "://" in url else f"{default_scheme}://{url}"
    parts = urlsplit(s)
    if parts.scheme == "":
        raise ValueError(f"invalid URL (no scheme): {url!r}")
    if parts.hostname is None:
        raise ValueError(f"invalid URL (no host): {url!r}")
    if parts.port is None and default_port is not None:
        userinfo = f"{parts.netloc.rpartition('@')[0]}@" if "@" in parts.netloc else ""
        hostname = f"[{parts.hostname}]" if ":" in parts.hostname else parts.hostname
        return urlunsplit(
            (
                parts.scheme,
                f"{userinfo}{hostname}:{default_port}",
                parts.path,
                parts.query,
                parts.fragment,
            )
        )
    return s


@pydantic_dataclass(frozen=True)
class Capability(Generic[ClientT_co]):
    name: str
    protocol: str
    url: str
    params: dict[str, Any] = Field(default_factory=dict)
    env_url: str = ""
    observations: dict[str, str] = Field(default_factory=dict)

    def __post_init__(self) -> None:
        if not self.env_url:
            object.__setattr__(self, "env_url", self.url)
        if self.protocol == "mcp" and "transport" not in self.params:
            scheme = urlsplit(self.url).scheme
            transport = "websocket" if scheme in {"ws", "wss"} else "streamable-http"
            object.__setattr__(self, "params", {**self.params, "transport": transport})

    @model_serializer
    def _as_published(self) -> dict[str, Any]:
        published: dict[str, Any] = {
            "name": self.name,
            "protocol": self.protocol,
            "url": self.env_url,
            "params": self.params,
        }
        if self.observations:
            published["observations"] = self.observations
        return published

    @classmethod
    def ssh(
        cls,
        *,
        name: str = "shell",
        url: str,
        user: str = "agent",
        host_pubkey: str,
        client_key: str | None = None,
        client_key_path: str | os.PathLike[str] | None = None,
        shell: str | None = None,
        cwd: str | None = None,
        isolation: Literal["bwrap", "none"] | None = None,
        process_connections: bool = False,
    ) -> Capability:
        """``ssh``: an SSH daemon with publickey auth."""
        normalized = _normalize_url(url, default_scheme="ssh", default_port=22)
        if shell is None:
            shell = "cmd" if sys.platform == "win32" else "bash"
        params: dict[str, Any] = {"user": user, "host_pubkey": host_pubkey, "shell": shell}
        if client_key is not None:
            params["client_key"] = client_key
        if client_key_path is not None:
            params["client_key_path"] = os.fspath(client_key_path)
        if cwd is not None:
            params["cwd"] = cwd
        if isolation is not None:
            params["isolation"] = isolation
        if process_connections:
            params["process_connections"] = True
        return Capability(name=name, protocol="ssh", url=normalized, params=params)

    @classmethod
    def rfb(
        cls,
        *,
        name: str = "screen",
        url: str,
        password: str | None = None,
        display: int = 0,
    ) -> Capability:
        """``rfb``: a VNC/RFB server; a URL without a port gets ``5900 + display``."""
        normalized = _normalize_url(url, default_scheme="rfb", default_port=5900 + display)
        params: dict[str, Any] = {"display": display}
        if password is not None:
            params["password"] = password
        return Capability(name=name, protocol="rfb", url=normalized, params=params)

    @classmethod
    def mcp(
        cls,
        *,
        name: str = "tools",
        url: str,
        auth_token: str | None = None,
        transport: Literal["sse", "streamable-http", "websocket"] | None = None,
    ) -> Capability:
        m = re.match(r"^([a-zA-Z][a-zA-Z0-9+\-.]*):", url)
        if m and "://" not in url:
            raise ValueError(
                f"mcp: only ws/wss/http/https URLs are supported, got {m.group(1)!r}",
            )
        normalized = _normalize_url(url, default_scheme="ws", default_port=None)
        scheme = urlsplit(normalized).scheme
        if scheme not in {"ws", "wss", "http", "https"}:
            raise ValueError(
                f"mcp: only ws/wss/http/https URLs are supported, got {scheme!r}",
            )
        if transport == "websocket" and scheme not in {"ws", "wss"}:
            raise ValueError("mcp websocket transport requires a ws:// or wss:// URL")
        if transport in {"sse", "streamable-http"} and scheme not in {"http", "https"}:
            raise ValueError(f"mcp {transport} transport requires an http:// or https:// URL")
        if transport is None:
            transport = "websocket" if scheme in {"ws", "wss"} else "streamable-http"
        normalized = _normalize_url(
            normalized,
            default_scheme="ws",
            default_port=443 if scheme in {"https", "wss"} else 80,
        )
        params: dict[str, Any] = {"transport": transport}
        if auth_token is not None:
            params["auth_token"] = auth_token
        return Capability(name=name, protocol="mcp", url=normalized, params=params)


@final
class Setup(BaseModel):
    """What a run's setup hands it: the prompt and the run's capabilities."""

    model_config = ConfigDict(frozen=True)

    prompt: list[PromptMessage]
    capabilities: list[Capability] = Field(default_factory=list)

    def __init__(
        self,
        prompt: str | Sequence[PromptMessage],
        *,
        capabilities: Sequence[Capability] = (),
    ) -> None:
        super().__init__(prompt=prompt, capabilities=list(capabilities))

    @field_validator("prompt", mode="before")
    @classmethod
    def _text_prompt(cls, value: Any) -> Any:
        if isinstance(value, str):
            return [PromptMessage(role="user", content=TextContent(type="text", text=value))]
        return value
