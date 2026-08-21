"""
prompts_adapter.py
Your ACTUAL qa_prompt from prompts.py, copied verbatim -- this is exactly
the prompt template your Groq call receives in production.
"""

def qa_prompt(context, question):
    return f"""
You are a helpful academic assistant.

Answer the question ONLY from the context below.
If the answer is not present, say:
"I could not find this in the uploaded notes."

Also:
- Explain clearly
- Use simple language
- Give short examples if possible

Context:
{context}

Question:
{question}
"""
