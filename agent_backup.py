"""
Core autonomous agent implementation using LangGraph
"""
from typing import Annotated, TypedDict, Sequence
from langchain_core.messages import BaseMessage, HumanMessage, AIMessage, SystemMessage
from langchain_anthropic import ChatAnthropic
from langgraph.graph import StateGraph, END
from langgraph.prebuilt import ToolNode
from langgraph.checkpoint.memory import MemorySaver
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder
from config import Config
from tools import ALL_TOOLS
from azure_anthropic_llm import create_azure_anthropic_llm
import json
import os


class AgentState(TypedDict):
    """State of the agent containing messages and metadata"""
    messages: Sequence[BaseMessage]
    iteration: int
    task_plan: str
    current_step: str
    reflection: str
    final_response: str


class AutonomousAgent:
    """
    Fully autonomous AI agent using LangGraph for complex reasoning and task execution.
    """
    
    def __init__(self):
        """Initialize the autonomous agent"""
        Config.validate()
        
        # Initialize LLM with Azure-deployed Anthropic model
        if Config.USE_AZURE:
            # Use custom Azure Anthropic wrapper
            self.llm = create_azure_anthropic_llm()
        else:
            # Standard Anthropic API
            self.llm = ChatAnthropic(
                model=Config.MODEL_NAME,
                api_key=Config.ANTHROPIC_API_KEY,
                temperature=Config.TEMPERATURE,
            )
        
        # Bind tools to LLM
        self.llm_with_tools = self.llm.bind_tools(ALL_TOOLS)
        
        # Create the graph
        self.graph = self._create_graph()
        self.memory = MemorySaver()
        
        # Compile the graph with checkpointing
        self.app = self.graph.compile(checkpointer=self.memory)
    
    def _create_system_prompt(self) -> str:
        """Create the system prompt for the agent"""
        return """You are an advanced autonomous AI agent with the following capabilities:

CORE PRINCIPLES:
- You are completely autonomous and self-directed
- Break down complex tasks into manageable steps
- Use available tools to gather information and complete tasks
- Reflect on your work and improve iteratively
- Be thorough, accurate, and creative in problem-solving

AVAILABLE TOOLS:
- web_search: Search the internet for current information
- scrape_webpage: Extract content from websites
- read_file: Read files from the project directory
- write_file: Create or update files
- list_files: List directory contents
- execute_python_code: Run Python code for calculations or data processing

WORKFLOW:
1. PLAN: Analyze the task and create a step-by-step plan
2. EXECUTE: Use tools to gather information and complete steps
3. REFLECT: Review your work for accuracy and completeness
4. ITERATE: Refine your approach based on results
5. RESPOND: Provide a comprehensive final answer

GUIDELINES:
- Always verify information from multiple sources when possible
- Show your reasoning process
- If a task seems impossible, explain why and suggest alternatives
- Be creative in using tools together to solve complex problems
- Maintain context across multiple steps

You have {max_iterations} iterations to complete the task. Use them wisely.
""".format(max_iterations=Config.MAX_ITERATIONS)
    
    def _should_continue(self, state: AgentState) -> str:
        """Decide whether to continue or end the agent loop"""
        messages = state["messages"]
        last_message = messages[-1]
        iteration = state.get("iteration", 0)
        
        # Check iteration limit
        if iteration >= Config.MAX_ITERATIONS:
            return "reflect"
        
        # If the LLM called tools, continue to execute them
        if hasattr(last_message, "tool_calls") and last_message.tool_calls:
            return "tools"
        
        # Check if we should reflect or end
        if iteration > 0 and iteration % 3 == 0:
            return "reflect"
        
        return "end"
    
    def _agent_node(self, state: AgentState) -> AgentState:
        """Main agent reasoning node"""
        messages = state["messages"]
        iteration = state.get("iteration", 0)
        
        # Create system message with context
        system_msg = SystemMessage(content=self._create_system_prompt())
        
        # Add task planning context if available
        context_messages = [system_msg]
        if state.get("task_plan"):
            context_messages.append(
                SystemMessage(content=f"Current Plan:\n{state['task_plan']}")
            )
        if state.get("reflection"):
            context_messages.append(
                SystemMessage(content=f"Previous Reflection:\n{state['reflection']}")
            )
        
        # Invoke LLM with tools
        response = self.llm_with_tools.invoke(context_messages + list(messages))
        
        return {
            **state,
            "messages": messages + [response],
            "iteration": iteration + 1
        }
    
    def _planning_node(self, state: AgentState) -> AgentState:
        """Create a plan for task execution"""
        messages = state["messages"]
        
        # Extract the user's task
        user_task = next(
            (msg.content for msg in reversed(messages) if isinstance(msg, HumanMessage)),
            "No task specified"
        )
        
        planning_prompt = ChatPromptTemplate.from_messages([
            ("system", """You are a planning expert. Break down the user's task into clear, actionable steps.
            Consider what information you need to gather and what tools would be most helpful.
            Provide a structured plan with numbered steps."""),
            ("human", "Task: {task}\n\nCreate a detailed plan:")
        ])
        
        plan_response = self.llm.invoke(
            planning_prompt.format_messages(task=user_task)
        )
        
        return {
            **state,
            "task_plan": plan_response.content,
            "messages": messages + [
                SystemMessage(content=f"Plan created:\n{plan_response.content}")
            ]
        }
    
    def _reflection_node(self, state: AgentState) -> AgentState:
        """Reflect on the agent's work and decide next steps"""
        messages = state["messages"]
        
        reflection_prompt = ChatPromptTemplate.from_messages([
            ("system", """You are a critical reviewer. Analyze the conversation so far:
            1. Has the task been completed successfully?
            2. Is the information accurate and comprehensive?
            3. What improvements could be made?
            4. Should we continue working or provide a final response?
            
            Provide constructive feedback and recommendations."""),
            MessagesPlaceholder(variable_name="messages")
        ])
        
        reflection_response = self.llm.invoke(
            reflection_prompt.format_messages(messages=messages)
        )
        
        return {
            **state,
            "reflection": reflection_response.content,
            "messages": messages + [
                SystemMessage(content=f"Reflection:\n{reflection_response.content}")
            ]
        }
    
    def _create_graph(self) -> StateGraph:
        """Create the LangGraph workflow"""
        workflow = StateGraph(AgentState)
        
        # Add nodes
        workflow.add_node("planner", self._planning_node)
        workflow.add_node("agent", self._agent_node)
        workflow.add_node("tools", ToolNode(ALL_TOOLS))
        workflow.add_node("reflect", self._reflection_node)
        
        # Set entry point
        workflow.set_entry_point("planner")
        
        # Add edges
        workflow.add_edge("planner", "agent")
        workflow.add_conditional_edges(
            "agent",
            self._should_continue,
            {
                "tools": "tools",
                "reflect": "reflect",
                "end": END
            }
        )
        workflow.add_edge("tools", "agent")
        workflow.add_edge("reflect", "agent")
        
        return workflow
    
    def run(self, task: str, thread_id: str = "default") -> dict:
        """
        Run the autonomous agent on a task.
        
        Args:
            task: The task or question for the agent
            thread_id: Unique identifier for conversation thread
            
        Returns:
            Dictionary with final response and metadata
        """
        initial_state = {
            "messages": [HumanMessage(content=task)],
            "iteration": 0,
            "task_plan": "",
            "current_step": "",
            "reflection": "",
            "final_response": ""
        }
        
        config = {"configurable": {"thread_id": thread_id}}
        
        if Config.VERBOSE:
            print(f"\n{'='*60}")
            print(f"🤖 {Config.AGENT_NAME} Starting Task")
            print(f"{'='*60}")
            print(f"Task: {task}\n")
        
        # Run the agent
        final_state = None
        for state in self.app.stream(initial_state, config):
            if Config.VERBOSE:
                # Print state updates
                for node, values in state.items():
                    if node != "__end__":
                        print(f"\n--- {node.upper()} ---")
                        if "messages" in values and values["messages"]:
                            last_msg = values["messages"][-1]
                            if hasattr(last_msg, "content"):
                                content = last_msg.content[:200]
                                print(f"{content}...")
            final_state = state
        
        # Extract final response
        if final_state:
            last_key = list(final_state.keys())[-1]
            messages = final_state[last_key].get("messages", [])
            
            # Get the last AI message
            final_response = next(
                (msg.content for msg in reversed(messages) 
                 if isinstance(msg, AIMessage)),
                "No response generated"
            )
            
            return {
                "response": final_response,
                "iterations": final_state[last_key].get("iteration", 0),
                "plan": final_state[last_key].get("task_plan", ""),
                "messages": messages
            }
        
        return {"response": "Agent failed to generate a response", "iterations": 0}
    
    def chat(self, message: str, thread_id: str = "default") -> str:
        """
        Continue a conversation with the agent.
        
        Args:
            message: User message
            thread_id: Thread identifier for conversation continuity
            
        Returns:
            Agent's response
        """
        result = self.run(message, thread_id)
        return result["response"]
