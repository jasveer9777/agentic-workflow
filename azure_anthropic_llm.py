"""
Custom Azure Anthropic LLM wrapper for LangChain / LangGraph.

This bridges the gap between LangChain's ChatModel interface and the
Azure-hosted Anthropic Messages API, which uses a different URL scheme
than Anthropic's own hosted endpoint.

Reference (working raw httpx call – from test_azure_claude.py):
    messages_url = f"{endpoint}/anthropic/v1/messages"
    headers      = {"api-key": key, "x-api-key": key,
                     "anthropic-version": "2023-06-01",
                     "content-type": "application/json"}
"""

from __future__ import annotations

from typing import Any, Dict, List, Optional, Sequence
from pydantic import Field

import httpx
import json

from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import (
    AIMessage,
    BaseMessage,
    HumanMessage,
    SystemMessage,
    ToolMessage,
)
from langchain_core.outputs import ChatGeneration, ChatResult
from langchain_core.callbacks import CallbackManagerForLLMRun
from langchain_core.tools import BaseTool

from config import Config


# ─── Helper ──────────────────────────────────────────────────────────

def _build_messages_url(endpoint: str) -> str:
    """Build the Azure Anthropic messages URL."""
    ep = endpoint.rstrip("/")
    if "/anthropic/v1" in ep:
        return f"{ep.rsplit('/messages', 1)[0]}/messages"
    if "/anthropic/" in ep:
        return f"{ep}/v1/messages"
    return f"{ep}/anthropic/v1/messages"


# ─── Chat Model ──────────────────────────────────────────────────────

class AzureAnthropicChat(BaseChatModel):
    """LangChain-compatible chat model for Azure-hosted Anthropic Claude."""

    model: str
    endpoint: str
    api_key: str
    temperature: float = 0.7
    max_tokens: int = 4096
    tool_defs: List[Dict] = Field(default_factory=list)

    class Config:               # pydantic config
        arbitrary_types_allowed = True

    # ── LangChain plumbing ────────────────────────────────────────

    @property
    def _llm_type(self) -> str:
        return "azure-anthropic"

    @property
    def _identifying_params(self) -> dict:
        return {"model": self.model, "endpoint": self.endpoint}

    # ── Tool binding ──────────────────────────────────────────────

    def bind_tools(
        self, tools: Sequence[BaseTool], **kwargs: Any
    ) -> "AzureAnthropicChat":
        """Return a *new* instance that includes Anthropic tool definitions."""
        defs: list[dict] = []
        for t in tools:
            schema = t.args if hasattr(t, "args") else {}
            defs.append({
                "name": t.name,
                "description": t.description,
                "input_schema": {
                    "type": "object",
                    "properties": schema,
                    "required": [],
                },
            })
        return self.__class__(
            model=self.model,
            endpoint=self.endpoint,
            api_key=self.api_key,
            temperature=self.temperature,
            max_tokens=self.max_tokens,
            tool_defs=defs,
        )

    # ── Message conversion ────────────────────────────────────────

    @staticmethod
    def _convert(
        messages: List[BaseMessage],
    ) -> tuple[list[dict], str | None]:
        """
        Convert LangChain messages → Anthropic API messages + system.

        Key rules for Anthropic's Messages API:
        • system is a top-level param, NOT a message.
        • assistant messages that contain tool_use blocks must be
          immediately followed by a *user* message whose content is
          a list of tool_result blocks (one per tool_use id).
        • Consecutive same-role messages are NOT allowed.
        """
        converted: list[dict] = []
        system_parts: list[str] = []

        for msg in messages:
            # ── System ────────────────────────────────────────────
            if isinstance(msg, SystemMessage):
                system_parts.append(msg.content)
                continue

            # ── Human ─────────────────────────────────────────────
            if isinstance(msg, HumanMessage):
                # Merge consecutive user messages
                if converted and converted[-1]["role"] == "user":
                    prev = converted[-1]["content"]
                    if isinstance(prev, str):
                        converted[-1]["content"] = prev + "\n\n" + msg.content
                    else:
                        converted[-1]["content"].append(
                            {"type": "text", "text": msg.content}
                        )
                else:
                    converted.append({"role": "user", "content": msg.content})
                continue

            # ── AI / Assistant ────────────────────────────────────
            if isinstance(msg, AIMessage):
                blocks: list[dict] = []
                if msg.content:
                    blocks.append({"type": "text", "text": msg.content})

                if hasattr(msg, "tool_calls") and msg.tool_calls:
                    for tc in msg.tool_calls:
                        blocks.append({
                            "type": "tool_use",
                            "id": tc["id"],
                            "name": tc["name"],
                            "input": tc.get("args", {}),
                        })

                if blocks:
                    converted.append({"role": "assistant", "content": blocks})
                continue

            # ── Tool result ───────────────────────────────────────
            if isinstance(msg, ToolMessage):
                result_block = {
                    "type": "tool_result",
                    "tool_use_id": getattr(msg, "tool_call_id", ""),
                    "content": msg.content,
                }
                # Must go inside a user message
                if (
                    converted
                    and converted[-1]["role"] == "user"
                    and isinstance(converted[-1]["content"], list)
                ):
                    converted[-1]["content"].append(result_block)
                else:
                    converted.append(
                        {"role": "user", "content": [result_block]}
                    )
                continue

        system_text = "\n\n".join(system_parts) if system_parts else None
        return converted, system_text

    # ── Core generation ───────────────────────────────────────────

    def _generate(
        self,
        messages: List[BaseMessage],
        stop: Optional[List[str]] = None,
        run_manager: Optional[CallbackManagerForLLMRun] = None,
        **kwargs: Any,
    ) -> ChatResult:
        api_msgs, system_text = self._convert(messages)

        url = _build_messages_url(self.endpoint)

        headers = {
            "content-type": "application/json",
            "api-key": self.api_key,
            "x-api-key": self.api_key,
            "anthropic-version": "2023-06-01",
        }

        payload: dict[str, Any] = {
            "model": self.model,
            "max_tokens": kwargs.get("max_tokens", self.max_tokens),
            "messages": api_msgs,
            "temperature": kwargs.get("temperature", self.temperature),
        }
        if system_text:
            payload["system"] = system_text
        if self.tool_defs:
            payload["tools"] = self.tool_defs
        if stop:
            payload["stop_sequences"] = stop

        # ── HTTP call (same pattern as test_azure_claude.py) ─────
        with httpx.Client(timeout=120.0) as client:
            resp = client.post(url, headers=headers, json=payload)

        if resp.status_code != 200:
            raise ValueError(
                f"Azure Anthropic API {resp.status_code}: {resp.text}"
            )

        body = resp.json()

        # ── Parse response ────────────────────────────────────────
        text = ""
        tool_calls: list[dict] = []
        for block in body.get("content", []):
            if block["type"] == "text":
                text += block.get("text", "")
            elif block["type"] == "tool_use":
                tool_calls.append({
                    "name": block["name"],
                    "args": block.get("input", {}),
                    "id": block["id"],
                })

        ai_msg = AIMessage(content=text, tool_calls=tool_calls) if tool_calls else AIMessage(content=text)
        return ChatResult(generations=[ChatGeneration(message=ai_msg)])


# ─── Factory ─────────────────────────────────────────────────────────

def create_azure_anthropic_llm() -> AzureAnthropicChat:
    return AzureAnthropicChat(
        model=Config.ANTHROPIC_DEPLOYMENT or Config.MODEL_NAME,
        endpoint=Config.ANTHROPIC_ENDPOINT,
        api_key=Config.ANTHROPIC_API_KEY,
        temperature=Config.TEMPERATURE,
    )
