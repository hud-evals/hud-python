from __future__ import annotations

from typing import TYPE_CHECKING, Any

import httpx2
import pytest

from hud.utils.platform import PlatformClient
from tests.fixtures.services import Reply

if TYPE_CHECKING:
    from tests.conftest import HudEnv
    from tests.fixtures.services import FakeServices

TASKSET = {"id": "eeeeeeee-0000-4000-8000-000000000001", "can_edit": True, "extra": [1, 2]}


async def test_a_write_is_retried_under_one_key_until_the_platform_answers(
    services: FakeServices, hud_env: HudEnv
) -> None:
    hud_env.set(HUD_API_KEY="k")
    failures = [Reply(status=code, headers={"Retry-After": "0"}) for code in (503, 429, 500, 409)]
    services.route("api", "POST", "/v2/tasksets", *failures, Reply(json=TASKSET))

    async with PlatformClient() as platform:
        assert await platform.post("/tasksets", dict[str, Any], json={"name": "a"}) == TASKSET
        assert await platform.post("/tasksets", dict[str, Any], json={"name": "b"}) == TASKSET

    *first, second = services.requests("api", "POST", "/v2/tasksets")
    assert [request.json for request in first] == [{"name": "a"}] * 5
    (key,) = {request.headers["idempotency-key"] for request in first}
    assert second.headers["idempotency-key"] != key


class FirstConnectsFail(httpx2.AsyncHTTPTransport):
    def __init__(self) -> None:
        super().__init__()
        self.failures = [httpx2.ConnectError, httpx2.ConnectTimeout]

    async def handle_async_request(self, request: httpx2.Request) -> httpx2.Response:
        if self.failures:
            raise self.failures.pop()("no connection", request=request)
        return await super().handle_async_request(request)


async def test_a_callers_http_client_carries_every_request_and_stays_open(
    services: FakeServices, hud_env: HudEnv
) -> None:
    hud_env.set(HUD_API_KEY="k")
    services.route("api", "GET", "/v2/tasksets/{id}", json=TASKSET)

    async with httpx2.AsyncClient(transport=FirstConnectsFail(), headers={"X-Mine": "yes"}) as http:
        for _ in range(2):
            async with PlatformClient(http=http) as platform:
                assert await platform.get("/tasksets/t", dict[str, Any]) == TASKSET

    sent = services.requests("api")
    assert [(request.bearer, request.headers["x-mine"]) for request in sent] == [("k", "yes")] * 2


async def test_the_api_key_goes_only_to_hud(services: FakeServices, hud_env: HudEnv) -> None:
    hud_env.set(HUD_API_KEY="k")
    services.route("runtime", "POST", "/runtime/sessions", json={"id": "s"})
    services.route("web", "GET", "/anything", json={})

    async with PlatformClient() as platform:
        await platform.post(f"{platform.settings.runtime_url}/runtime/sessions", object)
        with pytest.raises(ValueError, match="not a HUD service"):
            await platform.get(services.url("web") + "/anything", object)
        await platform.http.get(services.url("web") + "/anything")

    assert [(request.service, request.bearer) for request in services.requests()] == [
        ("runtime", "k"),
        ("web", None),
    ]
