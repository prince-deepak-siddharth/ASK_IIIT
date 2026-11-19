"""Shared LLM helpers for evaluation (Groq, with retry for rate limits)."""
import json
import os
import re
import time

from dotenv import load_dotenv
from langchain_groq import ChatGroq

load_dotenv()

# A stronger model for generating questions / judging than the 8B used by the agent,
# so the judge is not the same model being judged.
JUDGE_MODEL = os.getenv("EVAL_JUDGE_MODEL", "openai/gpt-oss-120b")
# Model that answers questions in eval_generation (stand-in for the agent's main_llm).
GEN_MODEL = os.getenv("EVAL_GEN_MODEL", "openai/gpt-oss-20b")


def get_llm(model: str = JUDGE_MODEL, temperature: float = 0.0) -> ChatGroq:
    return ChatGroq(model=model, temperature=temperature)


def call_json(llm, prompt: str, retries: int = 5) -> dict:
    """Invoke the LLM and parse the first JSON object in the reply."""
    delay = 5
    for attempt in range(retries):
        try:
            text = llm.invoke(prompt).content
            match = re.search(r"\{.*\}", text, re.DOTALL)
            return json.loads(match.group(0))
        except Exception as e:
            transient = getattr(e, "status_code", None) in (429, 500, 502, 503, 504) or isinstance(
                e, (json.JSONDecodeError, AttributeError, TimeoutError, ConnectionError))
            if attempt == retries - 1 or not transient:
                raise
            print(f"  LLM call failed ({type(e).__name__}); retrying in {delay}s")
            time.sleep(delay)
            delay *= 2
