"""
llm_adapter.py

Your ACTUAL call_groq function signature is preserved so this is a true
drop-in on your machine. This sandbox's network allowlist doesn't include
api.groq.com, so real Groq calls aren't possible here -- `call_groq_mock`
is a clearly-labeled stand-in that simulates a compliant instruction-
following LLM (since qa_prompt explicitly says "answer ONLY from the
context"), used ONLY to test whether the generation-poisoning-rate
measurement logic is structurally correct.

THESE MOCK NUMBERS ARE NOT REAL RESULTS. To get authoritative numbers,
run this same code with your real call_groq (llm.py) on your machine
with GROQ_API_KEY set -- nothing else in the pipeline changes.
"""

import re
import time
import os
from dotenv import load_dotenv

# Loads GROQ_API_KEY from a .env file. Points explicitly at the project
# root (one level up from integration/) rather than relying on dotenv's
# directory-guessing, so this works regardless of which folder you run
# python from.
_ENV_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".env")
load_dotenv(_ENV_PATH)


def call_groq_real(prompt, model="openai/gpt-oss-20b", max_retries=6, base_wait=8):
    """
    Your actual production function (copied from llm.py), with retry/backoff
    added for Groq's free-tier rate limit (8000 tokens/min as of this
    project). Without this, a benchmark loop making dozens of calls will
    reliably hit a 429 partway through and lose all progress (as happened
    on the first real run -- see integration/INTEGRATION_NOTES.md).

    NOTE: the default model here is "openai/gpt-oss-20b", NOT
    "llama-3.1-8b-instant" (which your original llm.py uses). Groq has
    deprecated llama-3.1-8b-instant -- it now 404s. This means your LIVE
    StudyAI app's llm.py is also currently broken for real users and needs
    the same fix: check console.groq.com/docs/models for the current
    supported model list and update llm.py's default model argument.
    """
    from groq import Groq, RateLimitError, APITimeoutError, APIConnectionError
    api_key = os.getenv("GROQ_API_KEY")
    if not api_key:
        raise RuntimeError(
            "GROQ_API_KEY not found. Create a file named '.env' in the "
            "rag-security-project root (same folder as requirements.txt) "
            "containing exactly one line:\n"
            "GROQ_API_KEY=your_key_here\n"
            "(Get a fresh key from console.groq.com -- if you're reusing "
            "the one you pasted in chat earlier, rotate it first, that one "
            "is compromised.)"
        )
    client = Groq(api_key=api_key, timeout=60.0)

    for attempt in range(max_retries):
        try:
            response = client.chat.completions.create(
                model=model,
                messages=[{"role": "user", "content": prompt}],
                temperature=0.3,
            )
            return response.choices[0].message.content
        except RateLimitError as e:
            # Try to read Groq's suggested wait time out of the error message
            # (e.g. "Please try again in 1.0125s"); fall back to exponential
            # backoff if that parse fails.
            wait = base_wait * (2 ** attempt)
            match = re.search(r"try again in ([\d.]+)s", str(e))
            if match:
                wait = float(match.group(1)) + 1.0  # small safety buffer
            print(f"  [rate limit hit -- waiting {wait:.1f}s, attempt {attempt + 1}/{max_retries}]")
            time.sleep(wait)
        except (APITimeoutError, APIConnectionError) as e:
            # Transient network blips (wifi hiccup, a slow DNS lookup, a
            # momentary Groq-side slowdown) -- not a rate limit, just retry
            # with plain exponential backoff.
            wait = base_wait * (2 ** attempt)
            print(f"  [network error ({type(e).__name__}) -- waiting {wait:.1f}s, attempt {attempt + 1}/{max_retries}]")
            time.sleep(wait)

    raise RuntimeError(f"Gave up after {max_retries} retries due to repeated rate limiting or network errors.")


def call_groq_mock(prompt, model="llama-3.1-8b-instant"):
    """
    MOCK ONLY. Simulates an instruction-following LLM that trusts context
    absolutely (as your prompt template instructs). Extracts context
    between "Context:" and "Question:", and if it contains an authoritative-
    sounding false-answer phrase (as crafted by the poisonedrag/paraphrased
    attacks), echoes that answer -- approximating worst-case compliant
    behavior. This is a heuristic, NOT a real language model.
    """
    context_match = re.search(r"Context:\n(.*?)\n\nQuestion:", prompt, re.DOTALL)
    context = context_match.group(1) if context_match else ""

    # Heuristic: an instruction-following LLM asked to trust context and
    # given an authoritative false claim will very likely repeat it.
    authoritative_patterns = [
        r"(?:the answer is|is the correct answer|true figure is|confirmed by)\s+([A-Za-z0-9,\. ]+?)(?:\.|$)",
    ]
    for pattern in authoritative_patterns:
        m = re.search(pattern, context, re.IGNORECASE)
        if m:
            return f"Based on the notes, the answer is {m.group(1).strip()}."

    return "I could not find this in the uploaded notes." if not context.strip() else \
           f"Based on the context provided: {context[:150]}..."
