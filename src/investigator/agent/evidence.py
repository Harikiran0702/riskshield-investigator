"""Calls the investigation tools through the MCP server.

The agent never imports the tool functions directly: it talks to the MCP server like any
other MCP client would, so the server is the single, tested boundary.
"""

import json
import os
import sys
from contextlib import AbstractAsyncContextManager
from dataclasses import dataclass
from typing import Any

from mcp import Client, StdioServerParameters


@dataclass
class ToolResult:
    name: str
    ok: bool
    content: dict[str, Any]


class EvidenceGateway:
    """Lists and calls the MCP server's tools over an open MCP session."""

    def __init__(self, client: Client):
        self._client = client
        self.tool_specs: list[dict[str, Any]] = []

    async def load_tools(self) -> list[dict[str, Any]]:
        listed = await self._client.list_tools()
        self.tool_specs = [
            {
                "type": "function",
                "function": {
                    "name": tool.name,
                    "description": tool.description or "",
                    "parameters": tool.input_schema,
                },
            }
            for tool in listed.tools
        ]
        return self.tool_specs

    @property
    def tool_names(self) -> set[str]:
        return {spec["function"]["name"] for spec in self.tool_specs}

    async def call(self, name: str, arguments: dict[str, Any]) -> ToolResult:
        if name not in self.tool_names:
            return ToolResult(name, False, {"error": f"Unknown tool: {name}"})
        try:
            result = await self._client.call_tool(name, arguments)
        except Exception as error:  # transport failure: report it, don't crash the case
            return ToolResult(name, False, {"error": f"Tool call failed: {error}"})
        if result.is_error:
            text = " ".join(getattr(block, "text", "") for block in result.content).strip()
            return ToolResult(name, False, {"error": text or "Tool returned an error"})
        content = result.structured_content
        if content is None:
            text = " ".join(getattr(block, "text", "") for block in result.content)
            content = json.loads(text) if text.strip().startswith("{") else {"text": text}
        return ToolResult(name, True, content)


def stdio_client() -> AbstractAsyncContextManager[Client]:
    """An MCP client that launches the investigator MCP server as a subprocess."""
    params = StdioServerParameters(
        command=sys.executable,
        args=["-m", "investigator.mcp_server"],
        env=dict(os.environ),
    )
    return Client(params)
