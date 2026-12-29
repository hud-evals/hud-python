from __future__ import annotations

import json
import subprocess
import time
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any, TypedDict

from hud.utils.process import inherit_environment

if TYPE_CHECKING:
    from pathlib import Path

AGENT_VARIABLES = (
    "ANTHROPIC_",
    "CLAUDE_",
    "CODEX_",
    "DISABLE_",
    "HUD_",
    "INFERENCE_",
    "IS_SANDBOX",
    "PI_",
)

LAUNCHER = r"""
#include <unistd.h>
int main(int argc, char **argv) {
    char *args[argc + 2];
    args[0] = "python3";
    args[1] = SCRIPT;
    for (int i = 1; i < argc; i++) args[i + 1] = argv[i];
    args[argc + 1] = 0;
    execvp(args[0], args);
    return 127;
}
"""

STUB = """#!/usr/bin/env python3
import json, os, subprocess, sys, tempfile, time

behavior = json.load(open({behavior!r}))
record = {{
    "argv": sys.argv[1:],
    "env": {{
        key: value
        for key, value in os.environ.items()
        if key.startswith({prefixes!r}) and value
    }},
    "stdin": sys.stdin.read(),
    "cwd": os.getcwd(),
    "pid": os.getpid(),
    "temp": sorted(os.listdir(tempfile.gettempdir())),
}}
# Pi reads its model, endpoint and request settings from models.json in its agent directory.
_pi_home = os.environ.get("PI_CODING_AGENT_DIR")
if _pi_home and os.path.exists(os.path.join(_pi_home, "models.json")):
    record["pi_models"] = json.load(open(os.path.join(_pi_home, "models.json")))


def drive_computer(server, actions):
    relay = subprocess.Popen(
        [server["command"], *server["args"]],
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        text=True,
    )

    def ask(message):
        relay.stdin.write(json.dumps(message) + "\\n")
        relay.stdin.flush()
        while True:
            reply = json.loads(relay.stdout.readline())
            if reply.get("id") == message["id"]:
                return reply

    ask({{"jsonrpc": "2.0", "id": 0, "method": "initialize", "params": {{
        "protocolVersion": "2025-06-18", "capabilities": {{}},
        "clientInfo": {{"name": "stub", "version": "0"}}}}}})
    initialized = {{"jsonrpc": "2.0", "method": "notifications/initialized"}}
    relay.stdin.write(json.dumps(initialized) + "\\n")
    results = []
    for index, arguments in enumerate(actions, start=1):
        reply = ask({{"jsonrpc": "2.0", "id": index, "method": "tools/call",
                     "params": {{"name": "computer", "arguments": arguments}}}})
        result = reply["result"]
        results.append({{
            "isError": result.get("isError", False),
            "content": [block.get("text") or block["type"] for block in result["content"]],
        }})
    # Like the real CLI, end the stdio server rather than wait for it to drain.
    relay.terminate()
    relay.wait()
    return results



# The entry for MCP server ``name`` in this CLI's config file, if it has one: pi reads
# mcp.json from its agent directory, Claude Code its --mcp-config file.
def configured_server(name):
    home = os.environ.get("PI_CODING_AGENT_DIR")
    if home:
        path = os.path.join(home, "mcp.json")
    elif "--mcp-config" in sys.argv:
        path = sys.argv[sys.argv.index("--mcp-config") + 1]
    else:
        return None
    return json.load(open(path))["mcpServers"][name] if os.path.exists(path) else None


# The url and headers this CLI was configured with for MCP server ``name``; codex takes
# its servers as -c overrides. Pi expands ${{VAR}} in headers.
def mcp_server(name):
    import re

    server = configured_server(name)
    if server is not None:
        return server["url"], {{
            key: re.sub(r"\\$\\{{(\\w+)\\}}", lambda m: os.environ[m.group(1)], value)
            for key, value in server.get("headers", {{}}).items()
        }}
    prefix = "mcp_servers." + name + "."
    config = {{}}
    for flag, value in zip(sys.argv[1:], sys.argv[2:]):
        if flag == "-c" and value.startswith(prefix):
            key, _, raw = value[len(prefix):].partition("=")
            # A JSON-quoted string, or a TOML inline table of JSON-quoted strings.
            config[key] = (
                {{json.loads(k): json.loads(v) for k, v in re.findall(
                    r'("(?:[^"\\\\]|\\\\.)*")=("(?:[^"\\\\]|\\\\.)*")', raw
                )}}
                if raw.startswith("{{")
                else json.loads(raw)
            )
    headers = dict(config.get("http_headers", {{}}))
    if "bearer_token_env_var" in config:
        headers["Authorization"] = "Bearer " + os.environ[config["bearer_token_env_var"]]
    return config["url"], headers


# Call ``tool`` over streamable HTTP, as the CLI would; return its result's text.
def call_mcp_tool(name, tool, arguments):
    import urllib.request

    url, headers = mcp_server(name)
    session = {{}}

    def post(message):
        request = urllib.request.Request(url, data=json.dumps(message).encode(), method="POST")
        for key, value in {{**headers, **session,
                           "Content-Type": "application/json",
                           "Accept": "application/json, text/event-stream"}}.items():
            request.add_header(key, value)
        with urllib.request.urlopen(request, timeout=30) as response:
            if "mcp-session-id" in response.headers:
                session["mcp-session-id"] = response.headers["mcp-session-id"]
            body = response.read().decode()
        if "id" not in message:
            return None
        if body.lstrip().startswith("{{"):
            return json.loads(body)
        return json.loads(next(
            line[len("data:"):] for line in body.splitlines() if line.startswith("data:")
        ))

    post({{"jsonrpc": "2.0", "id": 0, "method": "initialize", "params": {{
        "protocolVersion": "2025-06-18", "capabilities": {{}},
        "clientInfo": {{"name": "stub", "version": "0"}}}}}})
    post({{"jsonrpc": "2.0", "method": "notifications/initialized"}})
    reply = post({{"jsonrpc": "2.0", "id": 1, "method": "tools/call",
                  "params": {{"name": tool, "arguments": arguments}}}})
    return [block.get("text") for block in reply["result"]["content"]]


if behavior.get("computer"):
    record["computer"] = drive_computer(configured_server("computer-use"), behavior["computer"])

if behavior.get("mcp"):
    record["mcp"] = [call_mcp_tool(**call) for call in behavior["mcp"]]


# Ask the model Pi's --provider and --model name in models.json, over Chat Completions as
# an ``openai-completions`` provider is; a failed request fails the CLI, as Pi's would.
def ask_model():
    import urllib.request

    name = sys.argv[sys.argv.index("--model") + 1]
    provider = record["pi_models"]["providers"][sys.argv[sys.argv.index("--provider") + 1]]
    (model,) = [entry for entry in provider["models"] if entry["id"] == name]
    key = provider["apiKey"]
    key = os.environ[key[1:]] if key.startswith("$") else key
    body = {{"model": name, "messages": [{{"role": "user", "content": record["stdin"]}}],
            **model.get("samplingParams", {{}})}}
    request = urllib.request.Request(
        provider["baseUrl"].rstrip("/") + "/chat/completions",
        data=json.dumps(body).encode(),
        method="POST",
    )
    for header, value in {{**provider.get("headers", {{}}),
                          "Authorization": "Bearer " + key,
                          "Content-Type": "application/json"}}.items():
        request.add_header(header, value)
    with urllib.request.urlopen(request, timeout=30) as response:
        return json.load(response)["choices"][0]["message"]["content"]


if behavior.get("sends_model_request"):
    record["model_reply"] = ask_model()

# Named by time, not pid: sandboxed invocations share pids across pid namespaces.
capture = os.path.join({captures!r}, f"{{time.time_ns()}}-{{os.getpid()}}")
with open(capture, "w") as partial:
    json.dump(record, partial)
os.rename(capture, capture + ".json")

sys.stdout.write(behavior["stdout"])
sys.stdout.flush()
sys.stderr.write(behavior.get("stderr", ""))
sys.stderr.flush()
if behavior.get("hang"):
    time.sleep(60)
sys.exit(behavior.get("exit", 0))
"""


class McpCall(TypedDict):
    name: str
    tool: str
    arguments: dict[str, Any]


@dataclass
class Stub:
    root: Path
    name: str
    stdout: str = ""
    stderr: str = ""
    exit: int = 0
    hang: bool = False
    computer: list[dict[str, Any]] = field(default_factory=list[dict[str, Any]])
    mcp: list[McpCall] = field(default_factory=list[McpCall])
    sends_model_request: bool = False
    shebang: bool = False

    @property
    def bin(self) -> Path:
        return self.root / "bin"

    @property
    def captures_dir(self) -> Path:
        return self.root / "captures"

    def install(self) -> None:
        self.bin.mkdir(parents=True, exist_ok=True)
        self.captures_dir.mkdir(parents=True, exist_ok=True)
        for capture in self.captures_dir.glob("*.json"):
            capture.unlink()
        behavior = self.root / "behavior.json"
        behavior.write_text(
            json.dumps(
                {
                    "stdout": self.stdout,
                    "stderr": self.stderr,
                    "exit": self.exit,
                    "hang": self.hang,
                    "computer": self.computer,
                    "mcp": self.mcp,
                    "sends_model_request": self.sends_model_request,
                }
            )
        )
        executable = self.bin / self.name
        script = executable if self.shebang else self.root / f"{self.name}.py"
        script.write_text(
            STUB.format(
                behavior=str(behavior),
                prefixes=AGENT_VARIABLES,
                captures=str(self.captures_dir),
            )
        )
        script.chmod(0o755)
        if not self.shebang:
            subprocess.run(
                [
                    "cc",
                    f"-DSCRIPT={json.dumps(str(script))}",
                    "-o",
                    str(executable),
                    "-x",
                    "c",
                    "-",
                ],
                input=LAUNCHER,
                text=True,
                check=True,
            )

    def captures(self) -> list[dict[str, Any]]:
        return [json.loads(path.read_text()) for path in sorted(self.captures_dir.glob("*.json"))]

    def shell_env(self, *, path: str | None = None) -> dict[str, str]:
        home = self.root / "home"
        home.mkdir(parents=True, exist_ok=True)
        search = path or f"{self.bin}:/usr/local/bin:/usr/bin:/bin"
        (home / ".bash_profile").write_text(f"export PATH={search}\n")
        blanked = {key: "" for key in inherit_environment() if key.startswith(AGENT_VARIABLES)}
        return {**blanked, "HOME": str(home)}


def process_exited(pid: int, *, within: float = 10.0) -> bool:
    deadline = time.monotonic() + within
    while time.monotonic() < deadline:
        state = subprocess.run(
            ["ps", "-o", "stat=", "-p", str(pid)], capture_output=True, text=True, check=False
        ).stdout.strip()
        if not state or state.startswith("Z"):
            return True
        time.sleep(0.05)
    return False


def jsonl(*events: dict[str, Any]) -> str:
    return "".join(json.dumps(event) + "\n" for event in events)


def claude_response(
    *blocks: dict[str, Any], stop: str = "end_turn", output: int = 2, response_id: str = "msg"
) -> list[dict[str, Any]]:
    message = {
        "id": response_id,
        "type": "message",
        "role": "assistant",
        "model": "claude-test",
        "content": [],
        "stop_reason": None,
        "stop_sequence": None,
        "usage": {
            "input_tokens": 100,
            "cache_creation_input_tokens": 20,
            "cache_read_input_tokens": 1000,
            "output_tokens": 1,
        },
    }
    ending = {
        "type": "message_delta",
        "delta": {"stop_reason": stop, "stop_sequence": None},
        "usage": {"input_tokens": None, "output_tokens": output},
    }
    return [
        {"type": "stream_event", "event": {"type": "message_start", "message": message}},
        *({"type": "assistant", "message": {**message, "content": [block]}} for block in blocks),
        {"type": "stream_event", "event": ending},
        {"type": "stream_event", "event": {"type": "message_stop"}},
    ]


def claude_tool_result(call_id: str, text: str) -> dict[str, Any]:
    result = {"type": "tool_result", "tool_use_id": call_id, "content": text}
    return {"type": "user", "message": {"role": "user", "content": [result]}}


def claude_result(text: str = "done", *, is_error: bool = False) -> dict[str, Any]:
    return {
        "type": "result",
        "subtype": "success",
        "is_error": is_error,
        "result": text,
        "session_id": "session-1",
        "duration_ms": 5,
        "num_turns": 2,
        "total_cost_usd": 0.01,
    }


def codex_item(kind: str, item_id: str, **fields: Any) -> dict[str, Any]:
    return {"type": "item.completed", "item": {"id": item_id, "type": kind, **fields}}


CODEX_STARTED = {"type": "thread.started", "thread_id": "thread-1"}
CODEX_COMPLETED = {
    "type": "turn.completed",
    "usage": {"input_tokens": 20, "cached_input_tokens": 5, "output_tokens": 8},
}


def pi_assistant(
    *content: dict[str, Any], stop: str = "stop", error: str | None = None
) -> dict[str, Any]:
    message: dict[str, Any] = {
        "role": "assistant",
        "content": list(content),
        "api": "openai-completions",
        "provider": "inference",
        "model": "pi-test",
        "usage": {"input": 10, "output": 4, "cacheRead": 2, "cacheWrite": 0, "totalTokens": 16},
        "stopReason": stop,
        "timestamp": 0,
    }
    if error is not None:
        message["errorMessage"] = error
    return {"type": "message_end", "message": message}


def pi_tool_result(call_id: str, name: str, text: str, *, is_error: bool = False) -> dict[str, Any]:
    return {
        "type": "message_end",
        "message": {
            "role": "toolResult",
            "toolCallId": call_id,
            "toolName": name,
            "content": [{"type": "text", "text": text}],
            "isError": is_error,
            "timestamp": 0,
        },
    }


PI_STARTED = {"type": "session", "version": 3, "id": "session-1", "timestamp": "", "cwd": "/"}
PI_TURN_END = {"type": "turn_end", "toolResults": []}
PI_SETTLED = {"type": "agent_settled", "aborted": False}
PI_ABORTED = {"type": "agent_settled", "aborted": True}


def answer(cli: str, text: str) -> str:
    if cli == "claude":
        return jsonl(*claude_response({"type": "text", "text": text}), claude_result(text))
    if cli == "pi":
        return jsonl(PI_STARTED, pi_assistant({"type": "text", "text": text}), PI_SETTLED)
    return jsonl(
        CODEX_STARTED, codex_item("agent_message", "message-1", text=text), CODEX_COMPLETED
    )


def prompt(cli: str, stdin: str) -> str:
    if cli == "claude":
        return json.loads(stdin)["message"]["content"][0]["text"]
    return stdin
