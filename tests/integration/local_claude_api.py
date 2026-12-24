"""A stand-in for the Claude API on localhost, so the real bundled CLI can run for free.

The Agent SDK starts the Claude Code CLI as a subprocess. Pointing that CLI at this server
exercises everything between our options and the model (flags, the in-process MCP server,
hooks, limits, structured output) with a scripted model and no network.
"""

from __future__ import annotations

import json
import threading
from collections.abc import AsyncGenerator, Callable, Generator, Iterator, Sequence
from contextlib import asynccontextmanager, contextmanager
from dataclasses import replace
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any

from claude_agent_sdk import ClaudeAgentOptions

from agentic_credit_rag.protocols import AgentSession
from agentic_credit_rag.runner import SdkRunner

Request = dict[str, Any]
Block = dict[str, Any]
Turn = Callable[[Request], Sequence[Block]]


def tool_call(name: str, args: dict[str, Any], *, call_id: str = "toolu_1") -> Block:
    return {"type": "tool_use", "id": call_id, "name": name, "input": args}


class ApiError(Exception):
    """Raise from a turn to answer that request with an HTTP error instead."""

    def __init__(self, status: int, error_type: str, message: str) -> None:
        super().__init__(message)
        self.status = status
        self.body = {"type": "error", "error": {"type": error_type, "message": message}}


REFUSAL: Block = {"type": "refusal"}  # a turn of [REFUSAL] ends with stop_reason "refusal"


def _events(request: Request, blocks: Sequence[Block], output_tokens: int) -> Iterator[Request]:
    usage = {"input_tokens": 100, "output_tokens": output_tokens}
    message = {
        "id": "msg_local",
        "type": "message",
        "role": "assistant",
        "model": request["model"],
        "content": [],
        "stop_reason": None,
        "stop_sequence": None,
        "usage": {**usage, "output_tokens": 1},
    }
    yield {"type": "message_start", "message": message}
    refused = REFUSAL in blocks
    for i, block in enumerate(b for b in blocks if b is not REFUSAL):
        if block["type"] == "tool_use":
            start: Block = {**block, "input": {}}
            delta = {"type": "input_json_delta", "partial_json": json.dumps(block["input"])}
        else:
            start = {"type": "text", "text": ""}
            delta = {"type": "text_delta", "text": block["text"]}
        yield {"type": "content_block_start", "index": i, "content_block": start}
        yield {"type": "content_block_delta", "index": i, "delta": delta}
        yield {"type": "content_block_stop", "index": i}
    stop = "tool_use" if any(b["type"] == "tool_use" for b in blocks) else "end_turn"
    if refused:
        stop = "refusal"
    yield {
        "type": "message_delta",
        "delta": {"stop_reason": stop, "stop_sequence": None},
        "usage": usage,
    }
    yield {"type": "message_stop"}


class LocalClaudeApi:
    """Plays one scripted turn per model request, repeating the last one if asked for more."""

    def __init__(self, turns: Sequence[Turn], *, output_tokens: int = 50) -> None:
        self.turns = list(turns)
        self.output_tokens = output_tokens
        self.requests: list[Request] = []
        self.url = ""

    def reply(self, request: Request) -> Iterator[Request]:
        turn = self.turns[min(len(self.requests), len(self.turns) - 1)]
        self.requests.append(request)
        return _events(request, turn(request), self.output_tokens)

    @contextmanager
    def serve(self) -> Generator[LocalClaudeApi]:
        api = self

        class Handler(BaseHTTPRequestHandler):
            def do_POST(self) -> None:
                body = self.rfile.read(int(self.headers["content-length"]))
                if not self.path.startswith("/v1/messages?") and self.path != "/v1/messages":
                    self.send_error(404)
                    return
                try:
                    events = api.reply(json.loads(body))
                except ApiError as exc:
                    self.send_response(exc.status)
                    self.send_header("content-type", "application/json")
                    self.end_headers()
                    self.wfile.write(json.dumps(exc.body).encode())
                    return
                self.send_response(200)
                self.send_header("content-type", "text/event-stream")
                self.end_headers()
                for event in events:
                    data = f"event: {event['type']}\ndata: {json.dumps(event)}\n\n"
                    self.wfile.write(data.encode())

            def log_message(self, format: str, *args: Any) -> None:
                pass

        server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        self.url = f"http://127.0.0.1:{server.server_port}"
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        try:
            yield self
        finally:
            server.shutdown()
            server.server_close()


class LocalApiRunner(SdkRunner):
    """The real runner and CLI, with API calls sent to a ``LocalClaudeApi``."""

    def __init__(self, api: LocalClaudeApi, config_dir: str) -> None:
        self._env = {
            "ANTHROPIC_BASE_URL": api.url,
            "NO_PROXY": "127.0.0.1",
            "no_proxy": "127.0.0.1",
            "CLAUDE_CONFIG_DIR": config_dir,
            "CLAUDE_CODE_DISABLE_NONESSENTIAL_TRAFFIC": "1",
        }

    @asynccontextmanager
    async def session(self, options: ClaudeAgentOptions) -> AsyncGenerator[AgentSession]:
        options = replace(options, env={**options.env, **self._env})
        async with super().session(options) as session:
            yield session
