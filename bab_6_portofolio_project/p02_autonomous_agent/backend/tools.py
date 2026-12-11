import ast
import math
import operator
import os
import subprocess
import sys
import tempfile
from datetime import datetime
import requests

# --- 1. SAFE CALCULATOR ---
SAFE_OPERATORS = {
    ast.Add: operator.add,
    ast.Sub: operator.sub,
    ast.Mult: operator.mul,
    ast.Div: operator.truediv,
    ast.Pow: operator.pow,
    ast.USub: operator.neg,
}

SAFE_FUNCTIONS = {
    "sqrt": math.sqrt,
    "sin": math.sin,
    "cos": math.cos,
    "tan": math.tan,
    "log": math.log10,
    "ln": math.log,
    "abs": abs,
    "round": round,
}

def _eval_node(node):
    if isinstance(node, ast.Constant):
        if isinstance(node.value, (int, float)):
            return node.value
        raise ValueError("Unsupported constant")
    elif isinstance(node, ast.BinOp):
        op = SAFE_OPERATORS.get(type(node.op))
        if not op:
            raise ValueError(f"Unsupported operator: {type(node.op)}")
        return op(_eval_node(node.left), _eval_node(node.right))
    elif isinstance(node, ast.UnaryOp):
        op = SAFE_OPERATORS.get(type(node.op))
        if not op:
            raise ValueError("Unsupported unary operator")
        return op(_eval_node(node.operand))
    elif isinstance(node, ast.Call):
        func_name = node.func.id if isinstance(node.func, ast.Name) else None
        func = SAFE_FUNCTIONS.get(func_name)
        if not func:
            raise ValueError(f"Unsupported function: {func_name}")
        args = [_eval_node(arg) for arg in node.args]
        return func(*args)
    raise ValueError(f"Unsupported syntax: {type(node)}")

def calculator(expression: str) -> str:
    """Evaluasi ekspresi matematika secara aman."""
    try:
        tree = ast.parse(expression, mode="eval")
        result = _eval_node(tree.body)
        return f"Result: {result}"
    except Exception as e:
        return f"Calculator error: {str(e)}"

# --- 2. PYTHON REPL (SANDBOXED) ---
def python_repl(code: str) -> str:
    """Menjalankan kode Python di subprocess terisolasi."""
    with tempfile.NamedTemporaryFile(mode="w", suffix=".py", delete=False, encoding="utf-8") as f:
        f.write(code)
        fname = f.name
    try:
        result = subprocess.run(
            [sys.executable, fname],
            capture_output=True,
            text=True,
            timeout=10
        )
        output = result.stdout.strip()
        error = result.stderr.strip()
        if result.returncode != 0:
            return f"Execution Error:\n{error}"
        return output if output else "(Code executed successfully with no output)"
    except subprocess.TimeoutExpired:
        return "Execution Error: Code timed out (10s limit)."
    except Exception as e:
        return f"Execution Error: {str(e)}"
    finally:
        if os.path.exists(fname):
            os.remove(fname)

# --- 3. WEB SEARCH (DUCKDUCKGO INSTANT ANSWER) ---
def web_search(query: str) -> str:
    """Mencari informasi ringkas di web menggunakan DuckDuckGo API."""
    try:
        resp = requests.get(
            "https://api.duckduckgo.com/",
            params={"q": query, "format": "json", "no_html": 1},
            timeout=8
        )
        data = resp.json()
        results = []
        if data.get("AbstractText"):
            results.append(f"Summary: {data['AbstractText']}")
        for topic in data.get("RelatedTopics", [])[:3]:
            if isinstance(topic, dict) and topic.get("Text"):
                results.append(f"- {topic['Text']}")
        return "\n".join(results) if results else f"No instant results found for '{query}'."
    except Exception as e:
        return f"Search error: {str(e)}"

# --- 4. GET DATETIME ---
def get_datetime() -> str:
    """Mendapatkan tanggal dan waktu saat ini."""
    now = datetime.now()
    return now.strftime("Current Date & Time: %A, %d %B %Y - %H:%M:%S")

# --- 5. SAVE NOTE ---
NOTES_FILE = "agent_notes.txt"

def save_note(title: str, content: str) -> str:
    """Menyimpan catatan ke file lokal."""
    try:
        timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        with open(NOTES_FILE, "a", encoding="utf-8") as f:
            f.write(f"[{timestamp}] {title}\n{content}\n{'-'*40}\n")
        return f"Note '{title}' saved successfully to {NOTES_FILE}."
    except Exception as e:
        return f"Error saving note: {str(e)}"

# --- TOOL REGISTRY & OPENAI/OPENROUTER SCHEMAS ---
TOOL_FUNCTIONS = {
    "calculator": calculator,
    "python_repl": python_repl,
    "web_search": web_search,
    "get_datetime": get_datetime,
    "save_note": save_note,
}

TOOL_SCHEMAS = [
    {
        "type": "function",
        "function": {
            "name": "calculator",
            "description": "Evaluate mathematical expressions safely (supports +, -, *, /, **, sqrt, sin, cos, tan, log, ln, abs, round).",
            "parameters": {
                "type": "object",
                "properties": {
                    "expression": {"type": "string", "description": "Math expression, e.g., 'sqrt(144) * 5'"}
                },
                "required": ["expression"]
            }
        }
    },
    {
        "type": "function",
        "function": {
            "name": "python_repl",
            "description": "Execute Python code to perform data processing, simulations, or complex logic. Always use print() to see output.",
            "parameters": {
                "type": "object",
                "properties": {
                    "code": {"type": "string", "description": "Valid Python code to execute."}
                },
                "required": ["code"]
            }
        }
    },
    {
        "type": "function",
        "function": {
            "name": "web_search",
            "description": "Search the web for factual definitions, concepts, or general knowledge.",
            "parameters": {
                "type": "object",
                "properties": {
                    "query": {"type": "string", "description": "Search query keywords."}
                },
                "required": ["query"]
            }
        }
    },
    {
        "type": "function",
        "function": {
            "name": "get_datetime",
            "description": "Get the current local date, day of the week, and time.",
            "parameters": {
                "type": "object",
                "properties": {},
                "required": []
            }
        }
    },
    {
        "type": "function",
        "function": {
            "name": "save_note",
            "description": "Save an important summary, finding, or note to a local text file.",
            "parameters": {
                "type": "object",
                "properties": {
                    "title": {"type": "string", "description": "Title of the note"},
                    "content": {"type": "string", "description": "Body content of the note"}
                },
                "required": ["title", "content"]
            }
        }
    }
]
