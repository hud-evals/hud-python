"""Capability declarations + CapabilityClient ABC."""

from __future__ import annotations

import asyncio
import contextlib
import os
import re
import sys
from abc import ABC, abstractmethod
from contextlib import asynccontextmanager
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any, ClassVar, Generic, Literal, Self
from urllib.parse import urlsplit, urlunsplit

from typing_extensions import TypeVar

if TYPE_CHECKING:
    from collections.abc import AsyncGenerator

    from .mcp import MCPClient
    from .rfb import RFBClient
    from .ssh import SSHClient

_CONNECT_ATTEMPTS = 3
_CONNECT_BASE_DELAY_SECONDS = 0.25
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


@dataclass(frozen=True, slots=True)
class Capability(Generic[ClientT_co]):
    """One way into an environment: a named server speaking ``protocol`` at ``url``.

    ``url`` is the address a ``CapabilityClient`` dials. ``env_url`` is where the environment
    serves it, which code running inside the environment dials; the two differ once a
    session routes the capability to this process.

    ``Capability[SSHClient]`` names a capability by the client that speaks its protocol;
    an agent's ``__call__`` parameters use it to say what the agent takes.

    ``observations`` maps each record the capability can report of a run, such as a
    workspace's ``filetracking``, to the schema of its spans. Only the control channel
    opens one.
    """

    name: str
    protocol: str
    url: str
    params: dict[str, Any] = field(default_factory=dict)
    env_url: str = ""
    observations: dict[str, str] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if not self.env_url:
            object.__setattr__(self, "env_url", self.url)

    def to_manifest(self) -> dict[str, Any]:
        manifest: dict[str, Any] = {
            "name": self.name,
            "protocol": self.protocol,
            "url": self.url,
            "params": dict(self.params),
        }
        if self.observations:
            manifest["observations"] = dict(self.observations)
        return manifest

    @classmethod
    def from_manifest(cls, data: dict[str, Any]) -> Capability:
        # Environments built on released SDKs publish versioned ids; each protocol now
        # settles its version in its own handshake, so the id is the bare name.
        released = {"ssh/2": "ssh", "mcp/2025-11-25": "mcp", "rfb/3.8": "rfb", "cdp/1.3": "cdp"}
        protocol = released.get(data["protocol"], data["protocol"])
        url = data["url"]
        params = dict(data["params"]) if "params" in data and data["params"] is not None else {}
        if protocol == "mcp" and "transport" not in params:
            params["transport"] = (
                "websocket" if urlsplit(url).scheme in {"ws", "wss"} else "streamable-http"
            )
        return cls(
            name=data["name"],
            protocol=protocol,
            url=url,
            params=params,
            observations=dict(data.get("observations") or {}),
        )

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
        """``ssh`` — SSH daemon with publickey auth.

        ``client_key`` is the private key's content and works across network
        namespaces; ``client_key_path`` works only when client and daemon share a
        filesystem. ``shell`` (``bash``, ``powershell`` or ``cmd``) defaults to this
        platform's. ``cwd`` is where sessions start, a path in the session's own
        namespace. ``isolation`` records the sandbox actually granted to the workspace.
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
        """``rfb`` — VNC/RFB pixel + HID server.

        A URL without a port gets ``5900 + display``. Envs with several screens publish
        one capability per display.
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
    async def open(cls, cap: Capability) -> AsyncGenerator[Self]:
        """A connected client for ``cap``, closed on exit.

        Connecting retries while the capability's server comes up.
        """
        if cap.protocol != cls.protocol:
            raise ValueError(
                f"{cls.__name__} speaks {cls.protocol!r}; "
                f"capability {cap.name!r} is {cap.protocol!r}"
            )
        for attempt in range(_CONNECT_ATTEMPTS - 1):
            try:
                client = await cls.connect(cap)
                break
            except ConnectionError:
                await asyncio.sleep(_CONNECT_BASE_DELAY_SECONDS * 2**attempt)
        else:
            client = await cls.connect(cap)
        try:
            yield client
        finally:
            with contextlib.suppress(Exception):
                await client.close()
