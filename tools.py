"""
tools.py
========
The "hands" of the agent.

Each tool is:
  1. a normal Python function that does one real thing, and
  2. a matching JSON "schema" that DESCRIBES that function to the LLM
     (its name, what it does, and what arguments it takes).

The LLM never runs your code. It only reads the schemas, decides which tool
fits the user's request, and replies with the tool name + arguments. OUR code
(in agent.py) is what actually executes the function and hands the result back.
That separation is the whole idea behind "tool use" / "function calling".
"""

import ast
import json
import operator
import datetime
from pathlib import Path

# Where notes are stored on disk so they survive between runs.
NOTES_FILE = Path(__file__).parent / "notes.json"


# ---------------------------------------------------------------------------
# Tool 1: a SAFE calculator
# ---------------------------------------------------------------------------
# We do NOT use Python's built-in eval() on user input -- that is dangerous
# (it can run any code). Instead we parse the math expression into a syntax
# tree and walk it ourselves, allowing only numbers and basic math operators.
_ALLOWED_OPS = {
    ast.Add: operator.add,
    ast.Sub: operator.sub,
    ast.Mult: operator.mul,
    ast.Div: operator.truediv,
    ast.Pow: operator.pow,
    ast.Mod: operator.mod,
    ast.USub: operator.neg,
    ast.UAdd: operator.pos,
}


def _safe_eval(node):
    if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)):
        return node.value
    if isinstance(node, ast.BinOp) and type(node.op) in _ALLOWED_OPS:
        return _ALLOWED_OPS[type(node.op)](_safe_eval(node.left), _safe_eval(node.right))
    if isinstance(node, ast.UnaryOp) and type(node.op) in _ALLOWED_OPS:
        return _ALLOWED_OPS[type(node.op)](_safe_eval(node.operand))
    raise ValueError("Only basic arithmetic is allowed.")


def calculator(expression: str) -> str:
    try:
        tree = ast.parse(expression, mode="eval")
        result = _safe_eval(tree.body)
        return f"{expression} = {result}"
    except Exception:
        return f"Could not evaluate '{expression}'. Use only numbers and + - * / ** % ( )."


# ---------------------------------------------------------------------------
# Tool 2 + 3: a tiny persistent NOTES store
# ---------------------------------------------------------------------------
def _load_notes():
    if NOTES_FILE.exists():
        try:
            return json.loads(NOTES_FILE.read_text())
        except Exception:
            return []
    return []


def save_note(text: str) -> str:
    notes = _load_notes()
    notes.append({"text": text, "added": datetime.datetime.now().isoformat(timespec="seconds")})
    NOTES_FILE.write_text(json.dumps(notes, indent=2))
    return f"Saved note #{len(notes)}: {text!r}"


def list_notes() -> str:
    notes = _load_notes()
    if not notes:
        return "You have no saved notes yet."
    return "\n".join(f"{i}. {n['text']}  (added {n['added']})" for i, n in enumerate(notes, 1))


# ---------------------------------------------------------------------------
# Tool 4: current date / time
# ---------------------------------------------------------------------------
def get_datetime() -> str:
    return datetime.datetime.now().strftime("It is %A, %d %B %Y, %I:%M %p.")


# ---------------------------------------------------------------------------
# Tool 5: text statistics
# ---------------------------------------------------------------------------
def text_stats(text: str) -> str:
    words = len(text.split())
    chars = len(text)
    sentences = text.count(".") + text.count("!") + text.count("?")
    return f"{words} words, {chars} characters, ~{max(sentences, 1)} sentence(s)."


# ---------------------------------------------------------------------------
# The registry: maps a tool name -> the real Python function.
# agent.py uses this to actually run whatever the model asks for.
# ---------------------------------------------------------------------------
TOOL_FUNCTIONS = {
    "calculator": calculator,
    "save_note": save_note,
    "list_notes": list_notes,
    "get_datetime": get_datetime,
    "text_stats": text_stats,
}

# ---------------------------------------------------------------------------
# The schemas: how we DESCRIBE each tool to the LLM (OpenAI/Groq tool format).
# ---------------------------------------------------------------------------
TOOL_SCHEMAS = [
    {
        "type": "function",
        "function": {
            "name": "calculator",
            "description": "Evaluate a basic arithmetic expression and return the result.",
            "parameters": {
                "type": "object",
                "properties": {
                    "expression": {"type": "string", "description": "e.g. '12 * (3 + 4)'"}
                },
                "required": ["expression"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "save_note",
            "description": "Save a short note/reminder so the user can retrieve it later.",
            "parameters": {
                "type": "object",
                "properties": {"text": {"type": "string", "description": "The note to save."}},
                "required": ["text"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "list_notes",
            "description": "List all of the user's previously saved notes.",
            "parameters": {"type": "object", "properties": {}},
        },
    },
    {
        "type": "function",
        "function": {
            "name": "get_datetime",
            "description": "Get the current date and time.",
            "parameters": {"type": "object", "properties": {}},
        },
    },
    {
        "type": "function",
        "function": {
            "name": "text_stats",
            "description": "Count words, characters, and sentences in a piece of text.",
            "parameters": {
                "type": "object",
                "properties": {"text": {"type": "string", "description": "The text to analyse."}},
                "required": ["text"],
            },
        },
    },
]
