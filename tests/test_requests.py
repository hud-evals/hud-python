"""Which timeouts a request to the HUD API retries."""

from __future__ import annotations

import httpx2
import pytest

from hud.utils.exceptions import HudTimeoutError
from hud.utils.requests import make_request, make_request_sync


class TimesOut:
    """A server whose first ``count`` requests fail with ``error``, which no real server
    does on demand."""

    def __init__(self, error: type[httpx2.TimeoutException], count: int) -> None:
        self.error = error
        self.count = count
        self.attempts = 0

    def __call__(self, request: httpx2.Request) -> httpx2.Response:
        self.attempts += 1
        if self.attempts <= self.count:
            raise self.error("timed out", request=request)
        return httpx2.Response(200, json={"ok": True})

    async def request(self, *, blocking: bool) -> object:
        transport = httpx2.MockTransport(self)
        if blocking:
            with httpx2.Client(transport=transport) as client:
                return make_request_sync(
                    "POST", "http://hud.test", api_key="k", retry_delay=0, client=client
                )
        async with httpx2.AsyncClient(transport=transport) as client:
            return await make_request(
                "POST", "http://hud.test", api_key="k", retry_delay=0, client=client
            )


@pytest.mark.parametrize("blocking", [True, False], ids=["sync", "async"])
async def test_a_connection_that_times_out_is_retried(blocking: bool) -> None:
    server = TimesOut(httpx2.ConnectTimeout, 2)

    assert await server.request(blocking=blocking) == {"ok": True}
    assert server.attempts == 3


@pytest.mark.parametrize("blocking", [True, False], ids=["sync", "async"])
@pytest.mark.parametrize(
    ("error", "attempts"), [(httpx2.ConnectTimeout, 5), (httpx2.ReadTimeout, 1)]
)
async def test_a_timeout_ends_in_a_timeout_error_and_only_a_connect_is_tried_again(
    error: type[httpx2.TimeoutException], attempts: int, blocking: bool
) -> None:
    server = TimesOut(error, 100)

    with pytest.raises(HudTimeoutError):
        await server.request(blocking=blocking)
    assert server.attempts == attempts
