from __future__ import annotations

import asyncio
from typing import TYPE_CHECKING, Any, Literal

import httpx2
import pytest
from fastmcp import FastMCP
from fastmcp.exceptions import ToolError
from mcp.shared.exceptions import MCPError

from hud.capabilities import Capability, MCPClient
from hud.telemetry.context import get_mcp_trace_id, set_trace_context
from hud.types import TextContent
from tests.capabilities.conftest import relayed
from tests.conftest import eventually
from tests.fixtures.asgi import mcp_server, serve_asgi
from tests.fixtures.services import Reply

if TYPE_CHECKING:
    from collections.abc import Callable, Iterator

    from starlette.types import ASGIApp, Receive, Scope, Send

    from tests.fixtures.services import FakeServices, Request


def tools() -> FastMCP:
    server = FastMCP("tools")

    @server.tool
    def add(a: int, b: int) -> int:
        return a + b

    @server.tool(description="Always fail.")
    def refuse() -> str:
        raise ToolError("not today")

    return server


@pytest.mark.parametrize(("transport", "path"), [("streamable-http", "/mcp"), ("sse", "/sse")])
async def test_tool_calls_return_canonical_results_over_each_transport(
    transport: Literal["streamable-http", "sse"], path: str
) -> None:
    app = tools().http_app(transport=transport, path=path)
    async with serve_asgi(app) as port:
        client = await MCPClient.connect(
            Capability.mcp(url=f"http://127.0.0.1:{port}{path}", transport=transport)
        )
        try:
            added = await client.call_tool("add", {"a": 2, "b": 3})
            refused = await client.call_tool("refuse", {})
        finally:
            await client.close()

    assert (added.isError, added.structuredContent) == (False, {"result": 5})
    assert [block.model_dump(include={"type", "text"}) for block in added.content] == [
        {"type": "text", "text": "5"}
    ]
    assert refused.isError is True
    assert [block.model_dump(include={"type", "text"}) for block in refused.content] == [
        {"type": "text", "text": "not today"}
    ]


def bearer_only(app: ASGIApp, token: str, seen: list[str]) -> ASGIApp:

    async def gated(scope: Scope, receive: Receive, send: Send) -> None:
        if scope["type"] == "http":
            authorization = dict(scope["headers"]).get(b"authorization", b"").decode()
            seen.append(authorization)
            if authorization != f"Bearer {token}":
                await send({"type": "http.response.start", "status": 401, "headers": []})
                await send({"type": "http.response.body", "body": b""})
                return
        await app(scope, receive, send)

    return gated


async def test_an_auth_token_rides_every_request_and_is_needed_where_the_server_asks() -> None:
    seen: list[str] = []
    app = bearer_only(tools().http_app(path="/mcp"), "s3cret", seen)

    async with serve_asgi(app) as port:
        url = f"http://127.0.0.1:{port}/mcp"
        client = await MCPClient.connect(Capability.mcp(url=url, auth_token="s3cret"))
        try:
            added = await client.call_tool("add", {"a": 2, "b": 3})
        finally:
            await client.close()
        authorized = set(seen)
        with pytest.raises(MCPError):
            await MCPClient.connect(Capability.mcp(url=url))

    assert added.structuredContent == {"result": 5}
    assert authorized == {"Bearer s3cret"}


OUTPUT_SCHEMA = {
    "type": "object",
    "properties": {"n": {"type": "integer"}},
    "required": ["n"],
}


def result(request: Request, body: dict[str, Any]) -> Reply:
    return Reply(json={"jsonrpc": "2.0", "id": request.json["id"], "result": body})


class ScriptedMCPServer:
    def __init__(self, services: FakeServices, answer: Callable[[Request], Reply]) -> None:
        self.answer = answer
        self.url = f"{services.url('runtime')}/mcp"
        services.route("runtime", "POST", "/mcp", handler=self.post)
        services.route("runtime", "GET", "/mcp", Reply(status=405))
        services.route("runtime", "DELETE", "/mcp", Reply(json={}))
        self.services = services

    def post(self, request: Request) -> Reply:
        method = request.json.get("method")
        if method == "server/discover":
            error = {"code": -32601, "message": "Method not found"}
            return Reply(json={"jsonrpc": "2.0", "id": request.json["id"], "error": error})
        if method == "initialize":
            reply = result(
                request,
                {
                    "protocolVersion": request.json["params"]["protocolVersion"],
                    "capabilities": {"tools": {}},
                    "serverInfo": {"name": "fake", "version": "1"},
                },
            )
            reply.headers["mcp-session-id"] = "session-1"
            return reply
        if "id" not in request.json:
            return Reply(status=202, body=b"")
        if method == "tools/list":
            tool = {"name": "count", "inputSchema": {"type": "object"}}
            return result(request, {"tools": [{**tool, "outputSchema": OUTPUT_SCHEMA}]})
        return self.answer(request)

    def attempts(self) -> int:
        return sum(
            request.json.get("method") == "tools/call"
            for request in self.services.requests("runtime", "POST", "/mcp")
        )

    async def call(self) -> Any:
        client = await MCPClient.connect(Capability.mcp(url=self.url, transport="streamable-http"))
        try:
            return await asyncio.wait_for(client.call_tool("count", {}), timeout=30)
        finally:
            await client.close()


def status(code: int) -> Callable[[Request], Reply]:
    return lambda request: Reply(status=code, json={})


def unparseable(request: Request) -> Reply:
    del request
    return Reply(body=b"{not json", content_type="application/json")


def dropped(request: Request) -> Reply:
    del request

    def chunks() -> Iterator[bytes]:
        yield b'{"jsonrpc": "2.0", '
        raise ConnectionResetError("server went away")

    return Reply(stream=chunks(), content_type="application/json")


def cut_short(request: Request) -> Reply:
    del request

    def chunks() -> Iterator[bytes]:
        yield b'event: message\ndata: {"jsonrpc": "2.0", '
        raise ConnectionResetError("server went away")

    return Reply(stream=chunks(), content_type="text/event-stream")


def unanswered(request: Request) -> Reply:
    del request
    return Reply(stream=iter([b": keep-alive\n\n"]), content_type="text/event-stream")


@pytest.mark.parametrize(
    "answer",
    [
        pytest.param(status(503), id="gateway-503"),
        pytest.param(unparseable, id="unparseable-json"),
        pytest.param(dropped, id="connection-dropped"),
        pytest.param(cut_short, id="event-stream-cut-short"),
        pytest.param(unanswered, id="event-stream-ends-unanswered"),
        pytest.param(status(202), id="request-only-accepted"),
    ],
)
async def test_a_failing_tool_call_fails_once_instead_of_hanging(
    services: FakeServices, answer: Callable[[Request], Reply]
) -> None:
    server = ScriptedMCPServer(services, answer)

    with pytest.raises((MCPError, httpx2.TransportError)):
        await server.call()

    assert server.attempts() == 1


async def test_a_tool_call_after_the_connection_drops_reconnects() -> None:
    async with (
        mcp_server(tools()) as served,
        relayed(served) as (capability, flaky),
    ):
        client = await MCPClient.connect(capability)
        try:
            await client.call_tool("add", {"a": 2, "b": 3})
            accepted = flaky.accepted
            flaky.sever()
            added = await client.call_tool("add", {"a": 2, "b": 3})
        finally:
            await client.close()

    assert added.structuredContent == {"result": 5}
    assert flaky.accepted > accepted


async def test_a_tool_call_after_the_server_closes_a_reused_connection_reconnects() -> None:
    async with (
        mcp_server(tools()) as served,
        relayed(served) as (capability, flaky),
    ):
        client = await MCPClient.connect(capability)
        try:
            await client.call_tool("add", {"a": 2, "b": 3})
            flaky.drop_next_request()
            with pytest.raises(MCPError):
                await client.call_tool("add", {"a": 2, "b": 3})
            added = await client.call_tool("add", {"a": 2, "b": 3})
            listed = await client.list_tools()
        finally:
            await client.close()

    assert added.structuredContent == {"result": 5}
    assert {tool.name for tool in listed} == {"add", "refuse"}


async def test_a_call_after_close_raises_instead_of_reconnecting() -> None:
    async with (
        mcp_server(tools()) as served,
        relayed(served) as (capability, flaky),
    ):
        client = await MCPClient.connect(capability)
        await client.call_tool("add", {"a": 2, "b": 3})
        await client.close()
        accepted = flaky.accepted

        with pytest.raises(ConnectionError, match="is closed"):
            await client.call_tool("add", {"a": 2, "b": 3})
        with pytest.raises(ConnectionError, match="is closed"):
            await client.list_tools()

    assert flaky.accepted == accepted


async def test_close_ends_a_session_that_another_task_reconnected() -> None:
    async with (
        mcp_server(tools()) as served,
        relayed(served) as (capability, flaky),
    ):
        client = await MCPClient.connect(capability)
        await client.call_tool("add", {"a": 2, "b": 3})
        flaky.drop_next_request()
        with pytest.raises(MCPError):
            await asyncio.create_task(client.call_tool("add", {"a": 2, "b": 3}))
        await asyncio.create_task(client.call_tool("add", {"a": 2, "b": 3}))
        await client.close()

        await eventually(lambda: flaky.open == 0, within=2)


async def test_a_cancelled_and_a_timed_out_tool_call_end_and_the_next_one_runs() -> None:
    started: list[str] = []
    server = tools()

    @server.tool(description="Never answer.")
    async def wait() -> str:
        started.append("wait")
        await asyncio.Event().wait()
        return "unreachable"

    async with mcp_server(server) as capability:
        client = await MCPClient.connect(capability)
        try:
            call = asyncio.create_task(client.call_tool("wait", {}))
            await eventually(lambda: started == ["wait"])
            call.cancel()
            with pytest.raises(asyncio.CancelledError):
                await call

            with pytest.raises(TimeoutError):
                await asyncio.wait_for(client.call_tool("wait", {}), 0.5)
            await eventually(lambda: started == ["wait", "wait"])

            added = await client.call_tool("add", {"a": 2, "b": 3})
        finally:
            await client.close()

    assert added.structuredContent == {"result": 5}


async def test_a_tool_call_carries_the_callers_trace_id_to_the_server() -> None:
    server = FastMCP("probe")

    @server.tool(description="The trace id the call arrived with.")
    def whoami() -> str:
        return get_mcp_trace_id() or ""

    async with mcp_server(server) as capability:
        client = await MCPClient.connect(capability)
        try:
            with set_trace_context("child-trace"):
                result = await client.call_tool("whoami", {})
        finally:
            await client.close()

    assert result.content == [TextContent(type="text", text="child-trace")]
