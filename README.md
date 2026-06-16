![demo](demo.png)
# AI Tool-Calling Agent

A command-line AI assistant in Python that uses a large language model
(**Llama 3.3 via the Groq API**) with **function calling / tool use**: the model
reads your natural-language request, decides which of several real Python tools
to use, and our code runs that tool and feeds the result back — repeating until
the model gives a final answer.

It is not a wrapper that just forwards text to an LLM. The interesting part is
the **tool-use loop**, the same pattern that powers modern AI agents.

### What it can do
- **Calculator** — safely evaluates arithmetic (no `eval`; parsed with an AST).
- **Notes** — save and list short notes/reminders (persisted to `notes.json`).
- **Clock** — current date and time.
- **Text stats** — word / character / sentence counts.

The model picks the right tool automatically based on what you ask.

---

## Setup (Mac)

1. **Install Python 3** (if you don't have it): download from
   [python.org](https://www.python.org/downloads/) or run `brew install python`.
   Check with `python3 --version`.

2. **Get a free Groq API key** (no credit card):
   [console.groq.com](https://console.groq.com) → **API Keys** → **Create API Key**.

3. In the project folder, install dependencies:
   ```bash
   pip3 install -r requirements.txt
   ```

4. Create a file named **`.env`** next to the code (copy `.env.example`) and paste your key:
   ```
   GROQ_API_KEY=gsk_your_key_here
   ```

5. **Run it:**
   ```bash
   python3 main.py
   ```

### Try
```
you > what is 4821 * 39?
you > remind me to email the weekly report
you > list my notes
you > how many words are in "the quick brown fox jumps"?
```

---

## How it works (architecture)

```
main.py    -> chat loop (reads your input, prints replies)
agent.py   -> the tool-use loop: talk to the LLM, run tools, feed results back
tools.py   -> the real Python functions + JSON schemas that describe them to the LLM
config.py  -> model name + API key handling
```

**The loop (in `agent.py`):**
1. Send the conversation + tool *schemas* to the LLM.
2. The LLM replies **either** with a final answer (done) **or** with one or more
   *tool calls* (a tool name + arguments).
3. Our code executes each requested tool and appends the result to the conversation.
4. Go back to step 1 until the LLM stops asking for tools. A `MAX_TOOL_ROUNDS`
   cap prevents infinite loops.

The model never runs code — it only chooses tools. Execution stays in our hands,
which is what makes tool use controllable and safe.

---

## Notes for the interview (so you can defend it)

- **Why function calling?** It lets a language model take real actions (math,
  storage, lookups) accurately instead of "hallucinating" answers it can't compute.
- **How does the model know the tools?** Each tool has a JSON *schema* (name,
  description, parameters). We send those schemas with every request; the model
  reads them and returns structured tool calls.
- **Why a safe calculator instead of `eval`?** `eval` on user input can execute
  arbitrary code. We parse the expression into an AST and only allow numbers and
  basic operators.
- **Why Groq + a cloud model?** Speed and cost (free tier, sub-second responses),
  and it avoids running a heavy model locally on a non-GPU laptop.
- **What would you add next?** Streaming output, more tools (web search, file
  reading), conversation save/load, or exposing the tools over MCP.

## Swapping the model
If `llama-3.3-70b-versatile` ever errors, change `MODEL` in `config.py` to
`llama-3.1-8b-instant` or `openai/gpt-oss-120b` (both free tier).
