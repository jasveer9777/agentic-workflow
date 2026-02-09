"""
Core autonomous agent – LangGraph workflow with Azure Anthropic Claude.

ROOT CAUSE OF PREVIOUS BUG
===========================
``AgentState.messages`` was ``Sequence[BaseMessage]`` without a *reducer*.
LangGraph's built-in ``ToolNode`` returns **only** its new ToolMessages.
Without the ``add_messages`` reducer those new messages **replaced** the
entire conversation history, so the next agent call only saw ToolMessages
without the preceding AIMessage that contained the ``tool_use`` block →
400 from Anthropic.

FIX: use ``Annotated[list, add_messages]`` and have every node return
only **new** messages.
"""

from typing import Annotated, TypedDict
from langchain_core.messages import (
    AIMessage,
    BaseMessage,
    HumanMessage,
    SystemMessage,
    ToolMessage,
)
from langgraph.graph import StateGraph, END
from langgraph.graph.message import add_messages
from langgraph.checkpoint.memory import MemorySaver

from config import Config
from tools import ALL_TOOLS
from azure_anthropic_llm import create_azure_anthropic_llm


# ─── State ────────────────────────────────────────────────────────────

class AgentState(TypedDict):
    """
    ``messages`` uses the ``add_messages`` reducer so every node can
    return *only* its new messages and they are appended automatically.
    """
    messages: Annotated[list, add_messages]
    iteration: int
    task_plan: str
    reflection: str


# ─── Agent class ──────────────────────────────────────────────────────

class AutonomousAgent:

    def __init__(self):
        Config.validate()

        # LLM (plain – for planning / reflection)
        if Config.USE_AZURE:
            self.llm = create_azure_anthropic_llm()
        else:
            from langchain_anthropic import ChatAnthropic
            self.llm = ChatAnthropic(
                model=Config.MODEL_NAME,
                api_key=Config.ANTHROPIC_API_KEY,
                temperature=Config.TEMPERATURE,
            )

        # LLM with tools bound (for the agent reasoning node)
        self.llm_with_tools = self.llm.bind_tools(ALL_TOOLS)

        # Compile the graph
        self.memory = MemorySaver()
        self.app = self._build_graph().compile(checkpointer=self.memory)

    # ── system prompt ─────────────────────────────────────────────

    def _system_prompt(self, plan: str = "", reflection: str = "") -> str:
        parts = [
            "You are an advanced autonomous AI agent.",
            "",
            "AVAILABLE TOOLS:",
            "- web_search: search the internet via DuckDuckGo",
            "- scrape_webpage: extract content from a URL",
            "- read_file / write_file / list_files: local file operations",
            "- execute_python_code: run Python code safely",
            "",
            "GUIDELINES:",
            "- Be thorough, accurate, and creative.",
            "- If a tool call fails, try an alternative approach.",
            "- When you have enough information, provide a comprehensive "
            "  final answer as plain text (no tool calls).",
            f"- Max {Config.MAX_ITERATIONS} iterations.",
        ]
        if plan:
            parts += ["", "CURRENT PLAN:", plan]
        if reflection:
            parts += ["", "SELF-REFLECTION:", reflection]
        return "\n".join(parts)

    # ── routing ───────────────────────────────────────────────────

    def _should_continue(self, state: AgentState) -> str:
        msgs = state["messages"]
        last = msgs[-1] if msgs else None
        iteration = state.get("iteration", 0)

        if iteration >= Config.MAX_ITERATIONS:
            return "end"
        if last and hasattr(last, "tool_calls") and last.tool_calls:
            return "tools"
        return "end"

    # ── nodes ─────────────────────────────────────────────────────

    def _planner(self, state: AgentState) -> dict:
        """Creates a brief plan; stored in state, NOT in messages."""
        user_task = next(
            (m.content for m in reversed(state["messages"])
             if isinstance(m, HumanMessage)),
            "No task",
        )
        resp = self.llm.invoke([
            SystemMessage(content=(
                "You are a planning expert. Break the user's task "
                "into 2-5 concise numbered steps. Be brief."
            )),
            HumanMessage(content=f"Task: {user_task}"),
        ])

        if Config.VERBOSE:
            print(f"\n--- PLANNER ---\n{resp.content[:300]}...")

        # Only update metadata – do NOT touch the messages list
        return {"task_plan": resp.content, "iteration": 0}

    def _agent(self, state: AgentState) -> dict:
        """Main reasoning node. Returns one new AIMessage."""
        iteration = state.get("iteration", 0)
        system = SystemMessage(content=self._system_prompt(
            plan=state.get("task_plan", ""),
            reflection=state.get("reflection", ""),
        ))

        # [system] + full conversation history
        response = self.llm_with_tools.invoke(
            [system] + list(state["messages"])
        )

        if Config.VERBOSE:
            preview = (response.content or "")[:200]
            has_tc = bool(hasattr(response, "tool_calls") and response.tool_calls)
            print(f"\n--- AGENT (iter {iteration + 1}) ---\n{preview}...")
            if has_tc:
                print(f"Tool calls: {[tc['name'] for tc in response.tool_calls]}")

        # Return ONLY the new message – the reducer will append it
        return {"messages": [response], "iteration": iteration + 1}

    def _tools(self, state: AgentState) -> dict:
        """Execute every tool call from the last AI message."""
        last = state["messages"][-1]
        if not (hasattr(last, "tool_calls") and last.tool_calls):
            return {"messages": []}

        tool_map = {t.name: t for t in ALL_TOOLS}
        results: list[ToolMessage] = []

        for tc in last.tool_calls:
            name, args, tc_id = tc["name"], tc["args"], tc["id"]
            tool = tool_map.get(name)
            try:
                out = tool.invoke(args) if tool else f"Unknown tool: {name}"
            except Exception as exc:
                out = f"Error running {name}: {exc}"

            results.append(ToolMessage(content=str(out), tool_call_id=tc_id))

        if Config.VERBOSE:
            print("\n--- TOOLS ---")
            for tm in results:
                print(f"  [{tm.tool_call_id}] {str(tm.content)[:120]}...")

        # Return ONLY new messages – reducer appends
        return {"messages": results}

    # ── graph ─────────────────────────────────────────────────────

    def _build_graph(self) -> StateGraph:
        g = StateGraph(AgentState)

        g.add_node("planner", self._planner)
        g.add_node("agent", self._agent)
        g.add_node("tools", self._tools)

        g.set_entry_point("planner")
        g.add_edge("planner", "agent")
        g.add_conditional_edges(
            "agent",
            self._should_continue,
            {"tools": "tools", "end": END},
        )
        g.add_edge("tools", "agent")

        return g

    # ── public API ────────────────────────────────────────────────

    def run(self, task: str, thread_id: str = "default") -> dict:
        initial = {
            "messages": [HumanMessage(content=task)],
            "iteration": 0,
            "task_plan": "",
            "reflection": "",
        }
        cfg = {"configurable": {"thread_id": thread_id}}

        if Config.VERBOSE:
            print(f"\n{'=' * 60}")
            print(f"🤖 {Config.AGENT_NAME} Starting Task")
            print(f"{'=' * 60}")
            print(f"Task: {task}\n")

        for chunk in self.app.stream(initial, cfg):
            pass  # drive the generator to completion

        # Pull the full accumulated state from the checkpoint
        snapshot = self.app.get_state(cfg)
        state = snapshot.values if snapshot else {}

        response_text = "No response generated."
        for m in reversed(state.get("messages", [])):
            if isinstance(m, AIMessage) and m.content:
                response_text = m.content
                break

        return {
            "response": response_text,
            "iterations": state.get("iteration", 0),
            "plan": state.get("task_plan", ""),
        }

    def chat(self, message: str, thread_id: str = "default") -> str:
        return self.run(message, thread_id)["response"]
