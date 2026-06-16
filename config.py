"""
Configuration for the AI Tool-Calling Agent.

By default the agent talks to Groq's free, very fast Llama 3.3 model.
You only need a FREE API key from https://console.groq.com  (no credit card).
   1. Sign up / log in
   2. Left sidebar -> "API Keys" -> "Create API Key"
   3. Copy it into a file named  .env  next to this code, like:
          GROQ_API_KEY=gsk_your_key_here

Why Groq + a cloud model (instead of running a model on your laptop)?
   Your Mac is an Intel machine with no AI GPU, so a local LLM would crawl.
   Groq runs the model on their hardware and answers in well under a second,
   for free, which is the right choice for this project.
"""

import os
from dotenv import load_dotenv

load_dotenv()  # loads variables from a local .env file, if present

# ---- LLM settings -----------------------------------------------------------
GROQ_API_KEY = os.getenv("GROQ_API_KEY", "")

# Current Groq production model with the best tool-use support (verified June 2026).
# If you ever get a "model not found" error, swap to one of the alternates below.
MODEL = "llama-3.3-70b-versatile"
# Alternates (all on the free tier):
#   "llama-3.1-8b-instant"   -> smaller + faster, slightly weaker reasoning
#   "openai/gpt-oss-120b"    -> strong general model

# Safety cap: how many tool-calling rounds the agent may take for ONE user
# message before it must give a final answer. Stops any accidental infinite loop.
MAX_TOOL_ROUNDS = 6
