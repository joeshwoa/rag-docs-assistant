"""Test doubles: a scripted LLM that speaks the provider interface."""

import json

from app.stores.llm.base import ChatResult, GenerationProvider, StreamChunk, ToolCall


class ScriptedLLM(GenerationProvider):
    """Agent mode: first call asks for search_docs(question), then answers citing [S1].
    Simple/stream mode: answers from the first passage it was given, citing [S1]."""

    name = "fake"
    model = "fake-model"
    supports_tools = True

    def __init__(self, script: list[ChatResult] | None = None):
        self.script = list(script or [])
        self.requests: list[dict] = []

    async def chat(self, messages, tools=None, tool_choice=None):
        self.requests.append({"messages": [dict(m) for m in messages], "tools": tools, "tool_choice": tool_choice})
        if self.script:
            return self.script.pop(0)
        last = messages[-1]
        if tools and last["role"] == "user":
            return ChatResult(None, [ToolCall("call_1", "search_docs", json.dumps({"query": last["content"]}))], 50, 10)
        if last["role"] == "tool":
            first = json.loads(last["content"])["results"]
            text = f"{first[0]['text'][:60]} [{first[0]['label']}]" if first else "Not found in the documents."
            return ChatResult(text, [], 120, 20)
        return ChatResult("From the passages: answer [S1].", [], 100, 15)

    async def stream(self, messages):
        self.requests.append({"messages": messages, "stream": True})
        for piece in ["From ", "the ", "passages ", "[S1]."]:
            yield StreamChunk(delta=piece)
        yield StreamChunk(done=True, prompt_tokens=80, completion_tokens=6)
