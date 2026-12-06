"""``Capability`` declarations as environment code writes them."""

from __future__ import annotations

import warnings

from hud import Environment, Task
from hud.capabilities import Capability
from hud.clients.client import connect
from hud.runtime import LocalRuntime
from hud.utils.exceptions import HudDeprecationWarning


def test_a_versioned_protocol_id_warns_that_hud_v0_7_names_protocols_bare() -> None:
    with warnings.catch_warnings(record=True) as record:
        warnings.simplefilter("always")
        Capability.ssh(url="host", host_pubkey="key")
        Capability(name="browser", protocol="cdp", url="ws://host:9222")
        Capability(name="browser", protocol="cdp/1.3", url="ws://host:9222")

    warned = [
        (warning.filename, str(warning.message))
        for warning in record
        if warning.category is HudDeprecationWarning
    ]
    assert warned == [
        (
            __file__,
            "The versioned protocol id 'cdp/1.3' is deprecated and will be removed in "
            "hud v0.7.0; use the bare name 'cdp' there.",
        )
    ]


async def test_a_capability_the_client_routes_does_not_warn_about_its_protocol() -> None:
    env = Environment("tools")
    env.add_capability(Capability.mcp(url="http://127.0.0.1:9/mcp"))

    with warnings.catch_warnings(record=True) as record:
        warnings.simplefilter("always")
        async with (
            LocalRuntime(env)(Task(env="tools", id="x")) as runtime,
            connect(runtime) as client,
        ):
            routed = client.binding("tools")

    protocol_warnings = [str(w.message) for w in record if "protocol id" in str(w.message)]
    assert routed.url.startswith("http://127.0.0.1:"), routed
    assert routed.url != "http://127.0.0.1:9/mcp", routed
    assert protocol_warnings == []
