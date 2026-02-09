"""
Main entry point for the autonomous AI agent
"""
import sys
from rich.console import Console
from rich.panel import Panel
from rich.markdown import Markdown
from rich.prompt import Prompt
from agent import AutonomousAgent
from config import Config
import uuid


console = Console()


def print_welcome():
    """Print welcome message"""
    welcome_text = f"""
# 🤖 {Config.AGENT_NAME} - Autonomous AI Agent

Welcome! I'm a fully autonomous AI agent built with LangGraph.
I can help you with:
- Research and information gathering
- Code generation and execution
- File operations and data processing
- Complex problem-solving and planning
- Web scraping and analysis

**Commands:**
- Type your task or question
- `exit` or `quit` to end the session
- `clear` to start a new conversation
- `help` for more information
    """
    console.print(Panel(Markdown(welcome_text), border_style="Blue"))


def print_help():
    """Print help information"""
    help_text = """
# Available Commands

- **Normal chat**: Just type your message or task
- **exit/quit**: End the session
- **clear**: Start a new conversation thread
- **help**: Show this help message

# Example Tasks

1. "Research the latest developments in quantum computing and create a summary"
2. "Create a Python script to analyze CSV data and save the results"
3. "Search for information about climate change and write a report"
4. "Help me understand how transformers work in AI"
5. "Create a web scraper to extract data from a specific website"

The agent will autonomously plan and execute tasks using available tools!
    """
    console.print(Panel(Markdown(help_text), border_style="green"))


def interactive_mode():
    """Run the agent in interactive mode"""
    print_welcome()
    
    agent = AutonomousAgent()
    thread_id = str(uuid.uuid4())
    
    console.print("\n[bold green]Agent ready![/bold green] Type your task or 'help' for commands.\n")
    
    while True:
        try:
            # Get user input
            user_input = Prompt.ask("\n[bold cyan]You[/bold cyan]")
            
            if not user_input.strip():
                continue
            
            # Handle commands
            if user_input.lower() in ['exit', 'quit']:
                console.print("\n[bold yellow]Goodbye! 👋[/bold yellow]\n")
                break
            
            if user_input.lower() == 'clear':
                thread_id = str(uuid.uuid4())
                console.print("\n[green]✓ Started new conversation[/green]\n")
                continue
            
            if user_input.lower() == 'help':
                print_help()
                continue
            
            # Run the agent
            console.print(f"\n[bold magenta]🤖 {Config.AGENT_NAME}[/bold magenta] (thinking...)\n")
            
            result = agent.run(user_input, thread_id)
            
            # Display response
            console.print("\n" + "="*60)
            console.print(Panel(
                Markdown(result["response"]),
                title=f"🤖 {Config.AGENT_NAME} Response",
                border_style="Green"
            ))
            
            # Show metadata if verbose
            if Config.VERBOSE:
                console.print(f"\n[dim]Iterations: {result['iterations']}[/dim]")
        
        except KeyboardInterrupt:
            console.print("\n\n[yellow]Interrupted. Type 'exit' to quit.[/yellow]")
        except Exception as e:
            console.print(f"\n[bold red]Error:[/bold red] {str(e)}\n")


def run_single_task(task: str):
    """Run a single task and exit"""
    console.print(f"\n[bold cyan]Task:[/bold cyan] {task}\n")
    
    agent = AutonomousAgent()
    result = agent.run(task)
    
    console.print("\n" + "="*60)
    console.print(Panel(
        Markdown(result["response"]),
        title="🤖 Agent Response",
        border_style="magenta"
    ))
    console.print(f"\n[dim]Completed in {result['iterations']} iterations[/dim]\n")


def main():
    """Main entry point"""
    try:
        if len(sys.argv) > 1:
            # Run single task from command line
            task = " ".join(sys.argv[1:])
            run_single_task(task)
        else:
            # Interactive mode
            interactive_mode()
    except KeyboardInterrupt:
        console.print("\n\n[yellow]Exiting...[/yellow]\n")
    except Exception as e:
        console.print(f"\n[bold red]Fatal Error:[/bold red] {str(e)}\n")
        sys.exit(1)


if __name__ == "__main__":
    main()
