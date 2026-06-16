"""
agent.py
========
The "brain wiring" of the agent: it sends the conversation to the LLM, and if
the model decides to use a tool, it runs that tool and feeds the result back,
repeating until the model produces a normal text answer.

The tool-use loop (this is the part worth understanding for interviews):

    user message
        -> send conversation + tool schemas to the LLM
        -> LLM replies EITHER with a final answer  (done)
                         OR with one/more tool calls
        -> we execute each requested tool in OUR code
        -> we append each result back into the conversation
        -> send again, until the LLM stops asking for tools
"""

import json
from groq import Groq

import config
from tools import TOOL_FUNCTIONS, TOOL_SCHEMAS

SYSTEM_PROMPT = (
    "You are a concise, helpful command-line assistant. "
    "You have access to tools (a calculator, a notes store, a clock, and a text "
    "analyser). Use a tool whenever it gives a more accurate or useful answer than "
    "guessing, and otherwise just reply directly. Keep answers short and friendly."
)


class Agent:
    def __init__(self):
        if not config.GROQ_API_KEY:
            raise RuntimeError(
                "No GROQ_API_KEY found. Create a file named .env next to the code "
                "containing:  GROQ_API_KEY=your_key_here  (get one free at "
                "https://console.groq.com)."
            )
        self.client = Groq(api_key=config.GROQ_API_KEY)
        # The running conversation. We keep history so the agent remembers context.
        self.messages = [{"role": "system", "content": SYSTEM_PROMPT}]

    def _run_tool(self, name, arguments_json):
        """Execute one tool the model asked for and return its text result."""
        func = TOOL_FUNCTIONS.get(name)
        if func is None:
            return f"[error: unknown tool '{name}']"
        try:
            args = json.loads(arguments_json) if arguments_json else {}
            return str(func(**args))
        except Exception as e:
            return f"[error running {name}: {e}]"

    def ask(self, user_input: str) -> str:
        """Handle one user message, running tools as needed, and return the reply."""
        self.messages.append({"role": "user", "content": user_input})

        for _ in range(config.MAX_TOOL_ROUNDS):
            response = self.client.chat.completions.create(
                model=config.MODEL,
                messages=self.messages,
                tools=TOOL_SCHEMAS,
                tool_choice="auto",   # let the model decide whether to use a tool
                temperature=0.3,
            )
            msg = response.choices[0].message

            # No tool calls -> this is the final answer.
            if not msg.tool_calls:
                self.messages.append({"role": "assistant", "content": msg.content})
                return msg.content

            # Otherwise: record the assistant's tool request, run each tool,
            # and append the results so the model can use them next round.
            self.messages.append(
                {
                    "role": "assistant",
                    "content": msg.content or "",
                    "tool_calls": [
                        {
                            "id": tc.id,
                            "type": "function",
                            "function": {"name": tc.function.name, "arguments": tc.function.arguments},
                        }
                        for tc in msg.tool_calls
                    ],
                }
            )
            for tc in msg.tool_calls:
                result = self._run_tool(tc.function.name, tc.function.arguments)
                self.messages.append(
                    {"role": "tool", "tool_call_id": tc.id, "name": tc.function.name, "content": result}
                )

        return "(Stopped after too many tool steps — try rephrasing your request.)"
