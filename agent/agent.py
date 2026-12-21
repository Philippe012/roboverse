"""Answer a question with the served model, letting it call the Roboverse MCP tools."""

import argparse
import asyncio
import json
import os
import sys
from pathlib import Path

import httpx
from mcp import ClientSession, StdioServerParameters
from mcp.client.stdio import stdio_client
from mcp.types import Tool

ROOT = Path(__file__).resolve().parent.parent
GATEWAY = os.environ.get("ROBOVERSE_GATEWAY", "http://127.0.0.1:8000")
MAX_STEPS = 6
SYSTEM = (
    "You answer questions about GPU kernels measured on the user's RTX 3050 Ti. "
    "Use the tools to get real numbers and never invent measurements. Be brief."
)


def as_openai_tool(tool: Tool) -> dict:
    return {
        "type": "function",
        "function": {
            "name": tool.name,
            "description": tool.description,
            "parameters": tool.input_schema,
        },
    }


async def call_tool(session: ClientSession, call: dict) -> str:
    arguments = json.loads(call["function"]["arguments"] or "{}")
    result = await session.call_tool(call["function"]["name"], arguments)
    text = "\n".join(part.text for part in result.content if hasattr(part, "text"))
    return f"error: {text}" if result.is_error else text


async def answer(question: str, verbose: bool) -> str:
    server = StdioServerParameters(
        command=sys.executable, args=["-m", "agent.server"], cwd=ROOT, env=dict(os.environ)
    )
    async with stdio_client(server) as streams, ClientSession(*streams) as session:
        await session.initialize()
        tools = [as_openai_tool(t) for t in (await session.list_tools()).tools]
        messages: list[dict] = [
            {"role": "system", "content": SYSTEM},
            {"role": "user", "content": question},
        ]
        async with httpx.AsyncClient(base_url=GATEWAY, timeout=300) as client:
            for _ in range(MAX_STEPS):
                body = {"messages": messages, "tools": tools, "max_tokens": 512}
                response = await client.post("/v1/chat/completions", json=body)
                response.raise_for_status()
                message = response.json()["choices"][0]["message"]
                messages.append(message)
                calls = message.get("tool_calls") or []
                if not calls:
                    return message.get("content") or ""
                for call in calls:
                    output = await call_tool(session, call)
                    if verbose:
                        print(f"[{call['function']['name']}] {output[:300]}", file=sys.stderr)
                    messages.append({"role": "tool", "tool_call_id": call["id"], "content": output})
    return "Stopped after the maximum number of tool calls."


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("question")
    parser.add_argument("--verbose", action="store_true", help="print each tool call")
    args = parser.parse_args()
    print(asyncio.run(answer(args.question, args.verbose)))


if __name__ == "__main__":
    main()
