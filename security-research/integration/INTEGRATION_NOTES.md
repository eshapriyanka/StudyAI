# Integration with StudyAI — what's real, what's simulated

This folder wires the attack/defense benchmark into the ACTUAL structure of
your `StudyAI` repo (vector_store.py, tools.py, prompts.py, llm.py) instead
of a synthetic stand-in. It's meant to be run for real on your machine.

## What's 100% real here (identical to your repo)
- **`prompts_adapter.py`** — your exact `qa_prompt()`, copied verbatim.
- **`vector_store_adapter.py`** — your exact `create_vector_store()` logic
  (FAISS.from_documents), unchanged.
- **Retrieval mechanism** — real LangChain `FAISS` vector store, real
  `similarity_search()` / `similarity_search_with_score()` calls, real
  `Document` objects — the same calls your `tools.py` makes.
- **The attack surface itself** — a poisoned chunk enters your FAISS index
  exactly the way a real uploaded PDF's chunks would, via
  `FAISS.from_documents()`. Nothing about how the attack reaches your
  system is simulated.

## What's substituted, and why (sandbox constraints, not design choices)
| Real component | What I substituted | Why | Fix on your machine |
|---|---|---|---|
| `HuggingFaceEmbeddings` (MiniLM) | `LocalHashEmbeddings` (`local_embeddings.py`) | this sandbox's network allowlist doesn't include huggingface.co, so the real model can't download | swap the import back to `HuggingFaceEmbeddings` — one line, `vector_store_adapter.py` needs no other changes |
| `call_groq` (real Groq LLaMA call) | `call_groq_mock` (`llm_adapter.py`) | sandbox network allowlist doesn't include api.groq.com | swap to `call_groq_real` (included in `llm_adapter.py`, copied from your `llm.py`) — also one line |

## Why the mock LLM result still tells you something
`call_groq_mock` isn't a random placeholder — it specifically simulates the
**worst-case compliant behavior** your own prompt template invites: your
`qa_prompt` explicitly instructs the model to "answer ONLY from context,"
so a real LLM asked to trust an authoritative-sounding false statement in
context is *plausibly* going to repeat it, similar to what the mock does.
That's *directionally* informative, but it is not a substitute for the real
number.

## GPR (Generation Poisoning Rate) results — closed loop, mock LLM
| Attack | Poison rate | GPR no defense | GPR with defense | Reduction |
|---|---|---|---|---|
| naive | 0.2 | 100% | 75% | 25pp |
| naive | 0.5 | 100% | 40% | 60pp |
| poisonedrag | 0.2 | 100% | 25% | 75pp |
| poisonedrag | 0.5 | 80% | **0%** | 80pp |
| paraphrased | 0.2 | 100% | 25% | 75pp |
| paraphrased | 0.5 | 80% | 20% | 60pp |

**Read this as a hypothesis, not a result**, until re-run with real Groq
calls. The honest claim for a resume/SOP right now is: *"built a closed-loop
benchmark measuring end-to-end generation poisoning, not just retrieval
poisoning, against my own deployed RAG system's real vector store and
prompt template"* — the exact numbers need the real-LLM re-run first.

## To get authoritative numbers (5-minute change)
1. In `vector_store_adapter.py`: replace `LocalHashEmbeddings` with
   `HuggingFaceEmbeddings(model_name="sentence-transformers/all-MiniLM-L6-v2")`
2. In `integration_benchmark.py`: replace `call_groq_mock` with
   `call_groq_real`, and set `GROQ_API_KEY` in your environment
3. Re-run `python3 integration_benchmark.py`

Nothing else changes — the attack generation, defense filters, and benchmark
loop are already wired to your real pipeline structure.
