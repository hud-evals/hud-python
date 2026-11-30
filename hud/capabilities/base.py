"""Capability declarations + CapabilityClient ABC."""

from __future__ import annotations

import logging
import os
import re
import sys
from abc import ABC, abstractmethod
from contextlib import asynccontextmanager
from typing import TYPE_CHECKING, Any, ClassVar, Generic, Literal, Self
from urllib.parse import urlsplit, urlunsplit

from pydantic import Field, model_serializer
from pydantic.dataclasses import dataclass
from typing_extensions import TypeVar

if TYPE_CHECKING:
    from collections.abc import AsyncGenerator

    from .mcp import MCPClient
    from .rfb import RFBClient
    from .ssh import SSHClient

LOGGER = logging.getLogger("hud.capabilities")
ClientT_co = TypeVar(
    "ClientT_co", bound="CapabilityClient", covariant=True, default="CapabilityClient"
)


def _normalize_url(url: str, *, default_scheme: str, default_port: int | None) -> str:
    """Coerce shorthand ``host[:port]`` into a full ``scheme://host:port[/path]`` URL."""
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


@dataclass(frozen=True)
class Capability(Generic[ClientT_co]):
    """One way into an environment: a named server speaking ``protocol`` at ``url``.

    ``url`` is where a ``CapabilityClient`` dials; ``env_url`` is where the environment serves it,
    which code inside the environment dials. ``Capability[Client]`` in an agent's ``__call__``
    names one by the client that speaks it. ``observations`` maps what it reports of a run to
    each record's schema. It serializes at ``env_url``, as the environment publishes it.
    """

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
    ) -> Capability[SSHClient]:
        """``ssh``: an SSH daemon with publickey auth.

        ``client_key`` (the key's content) works across network namespaces, ``client_key_path``
        only on a shared filesystem. ``shell`` defaults to this platform's; ``cwd`` is a path in the
        session's own namespace; ``isolation`` is the sandbox the workspace was granted.
        """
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
    ) -> Capability[RFBClient]:
        """``rfb``: a VNC/RFB server; a URL without a port gets ``5900 + display``.

        An environment with several screens publishes one capability per display.
        """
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
    ) -> Capability[MCPClient]:
        """``mcp`` — MCP server (ws/wss/http/https; no stdio)."""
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


class CapabilityClient(ABC):
    """Live connection to a ``Capability``; subclasses expose protocol-native methods."""

    protocol: ClassVar[str]

    @classmethod
    @abstractmethod
    async def connect(cls, cap: Capability) -> Self: ...

    @abstractmethod
    async def close(self) -> None: ...

    @classmethod
    @asynccontextmanager
    async def open(cls, capability: Capability) -> AsyncGenerator[Self]:
        """A connected client for ``capability``, closed on exit."""
        if capability.protocol != cls.protocol:
            raise ValueError(
                f"{cls.__name__} speaks {cls.protocol!r}; "
                f"capability {capability.name!r} is {capability.protocol!r}"
            )
        client = await cls.connect(capability)
        try:
            yield client
        finally:
            try:
                await client.close()
            except Exception:
                # Logged, not raised over whatever ended the block.
                LOGGER.exception(
                    "closing %s for capability %r failed", cls.__name__, capability.name
                )
