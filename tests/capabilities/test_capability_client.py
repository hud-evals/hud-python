"""Opening a capability with the client for its protocol, as a harness package does."""

from __future__ import annotations

from typing import ClassVar, Self

import pytest

from hud.capabilities import Capability, CapabilityClient


class EchoClient(CapabilityClient):
    """A client for a protocol the SDK ships no client for, defined the way RUA defines its own."""

    protocol: ClassVar[str] = "echo"

    def __init__(self, capability: Capability) -> None:
        self.capability = capability
        self.closed = False

    @classmethod
    async def connect(cls, cap: Capability) -> Self:
        return cls(cap)

    async def close(self) -> None:
        self.closed = True


async def test_a_client_opens_a_capability_of_its_protocol_and_closes_it() -> None:
    echo = Capability(name="echo", protocol="echo", url="tcp://environment:7100")
    async with EchoClient.open(echo) as opened:
        assert not opened.closed

    assert (opened.capability.name, opened.closed) == ("echo", True)


async def test_a_client_refuses_a_capability_of_another_protocol() -> None:
    shell = Capability(name="shell", protocol="ssh", url="ssh://environment:22")
    with pytest.raises(ValueError, match="EchoClient speaks 'echo'; capability 'shell' is 'ssh'"):
        async with EchoClient.open(shell):
            pass


def test_a_released_environments_versioned_protocol_ids_read_as_names() -> None:
    read = [
        Capability.from_manifest({"name": name, "protocol": protocol, "url": url}).protocol
        for name, protocol, url in (
            ("shell", "ssh/2", "ssh://environment:22"),
            ("tools", "mcp/2025-11-25", "http://environment:8000/mcp"),
            ("screen", "rfb/3.8", "rfb://environment:5900"),
            ("browser", "cdp/1.3", "ws://environment:9222"),
            ("robot", "openpi/0", "ws://environment:9091"),
        )
    ]

    assert read == ["ssh", "mcp", "rfb", "cdp", "openpi/0"]
