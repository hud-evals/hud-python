"""``Capability`` declarations as environment code writes them."""

from __future__ import annotations

import warnings

from hud.capabilities import Capability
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
