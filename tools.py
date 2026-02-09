"""
Custom tools for the autonomous agent
"""
from langchain_core.tools import tool
from typing import Optional
import requests
from bs4 import BeautifulSoup
import html2text
import json
import os


@tool
def web_search(query: str, num_results: int = 5) -> str:
    """
    Search the web using DuckDuckGo for current information.

    Args:
        query: The search query
        num_results: Number of results to return (default 5)

    Returns:
        JSON string with search results
    """
    try:
        # Try the new ddgs package first, fall back to old name
        try:
            from ddgs import DDGS
        except ImportError:
            from duckduckgo_search import DDGS

        results = []
        with DDGS() as ddgs:
            for result in ddgs.text(query, max_results=num_results):
                results.append({
                    "title": result.get("title", ""),
                    "url": result.get("href", ""),
                    "snippet": result.get("body", ""),
                })

        if not results:
            return "No search results found."

        return json.dumps(results, indent=2)
    except Exception as e:
        return f"Error performing search: {e}"


@tool
def scrape_webpage(url: str) -> str:
    """
    Scrape content from a webpage and convert to readable text.

    Args:
        url: The URL to scrape

    Returns:
        Extracted text content from the webpage
    """
    try:
        headers = {
            "User-Agent": (
                "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
                "AppleWebKit/537.36"
            )
        }
        response = requests.get(url, headers=headers, timeout=10)
        response.raise_for_status()

        soup = BeautifulSoup(response.content, "html.parser")
        for script in soup(["script", "style"]):
            script.decompose()

        h = html2text.HTML2Text()
        h.ignore_links = False
        text = h.handle(str(soup))

        if len(text) > 5000:
            text = text[:5000] + "\n\n[Content truncated...]"
        return text
    except Exception as e:
        return f"Error scraping webpage: {e}"


@tool
def read_file(file_path: str) -> str:
    """
    Read content from a file.

    Args:
        file_path: Path to the file to read

    Returns:
        File content as string
    """
    try:
        abs_path = os.path.abspath(file_path)
        project_root = os.path.abspath(os.getcwd())
        if not abs_path.startswith(project_root):
            return "Error: Access denied – file outside project directory"
        with open(abs_path, "r", encoding="utf-8") as f:
            return f.read()
    except Exception as e:
        return f"Error reading file: {e}"


@tool
def write_file(file_path: str, content: str) -> str:
    """
    Write content to a file.

    Args:
        file_path: Path to the file to write
        content: Content to write to the file

    Returns:
        Success message or error
    """
    try:
        abs_path = os.path.abspath(file_path)
        project_root = os.path.abspath(os.getcwd())
        if not abs_path.startswith(project_root):
            return "Error: Access denied – file outside project directory"
        os.makedirs(os.path.dirname(abs_path) or ".", exist_ok=True)
        with open(abs_path, "w", encoding="utf-8") as f:
            f.write(content)
        return f"Successfully wrote to {file_path}"
    except Exception as e:
        return f"Error writing file: {e}"


@tool
def list_files(directory: str = ".") -> str:
    """
    List files and directories in a given path.

    Args:
        directory: Directory path to list (default current directory)

    Returns:
        JSON string with file and directory listing
    """
    try:
        abs_path = os.path.abspath(directory)
        project_root = os.path.abspath(os.getcwd())
        if not abs_path.startswith(project_root):
            return "Error: Access denied – directory outside project"
        items = []
        for item in os.listdir(abs_path):
            item_path = os.path.join(abs_path, item)
            items.append({
                "name": item,
                "type": "directory" if os.path.isdir(item_path) else "file",
                "size": (
                    os.path.getsize(item_path) if os.path.isfile(item_path) else None
                ),
            })
        return json.dumps(items, indent=2)
    except Exception as e:
        return f"Error listing directory: {e}"


@tool
def execute_python_code(code: str) -> str:
    """
    Execute Python code safely in a restricted environment.

    Args:
        code: Python code to execute

    Returns:
        Output from code execution
    """
    try:
        namespace = {
            "__builtins__": {
                "print": print,
                "len": len,
                "range": range,
                "str": str,
                "int": int,
                "float": float,
                "list": list,
                "dict": dict,
                "set": set,
                "tuple": tuple,
                "abs": abs,
                "sum": sum,
                "min": min,
                "max": max,
                "sorted": sorted,
                "enumerate": enumerate,
                "zip": zip,
                "map": map,
                "filter": filter,
                "isinstance": isinstance,
                "type": type,
                "bool": bool,
                "round": round,
            }
        }
        from io import StringIO
        import sys

        old_stdout = sys.stdout
        sys.stdout = StringIO()
        try:
            exec(code, namespace)
            output = sys.stdout.getvalue()
        finally:
            sys.stdout = old_stdout

        return output if output else "Code executed successfully (no output)"
    except Exception as e:
        return f"Error executing code: {e}"


# Export all tools
ALL_TOOLS = [
    web_search,
    scrape_webpage,
    read_file,
    write_file,
    list_files,
    execute_python_code,
]
