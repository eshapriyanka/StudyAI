# StudyAI — RAG-Based PDF Assistant

### StudyAI is an intelligent learning assistant that transforms static lecture notes into an interactive study environment. Built using Retrieval-Augmented Generation (RAG), StudyAI enables students to upload academic PDFs and interact with them through natural language queries, automated summarization, quiz generation, and personalized study planning. The system incorporates intent-based routing and session memory to provide context-aware responses and support follow-up interactions, creating a more engaging and efficient learning experience.

Try it here: https://studyaibyesha.streamlit.app/
---

## Features

### RAG-Powered Question Answering
- Retrieves relevant content from uploaded lecture notes using semantic similarity search.  
- Generates accurate, context-grounded answers instead of relying solely on model knowledge.

### Intent-Based Task Routing
- Automatically identifies user intent and routes requests to specialized modules. 
- Supports multiple academic tasks through a unified interface.  

### Context-Aware Session Memory
- Maintains interaction history within a session. 
- Enables refinement-based follow-up queries without reprocessing documents.

### Multi-Tool Learning Assistant
- Question Answering 
- Summarization
- Quiz Generation
- Study Plan Creation
- Follow-Up Refinement
  - "make it shorter"
  - "explain better"
  - "make it harder"
- The system utilizes previous responses as context to generate improved outputs.

---

## Architecture Flow

```text
                     +----------------+
                     |   PDF Upload   |
                     +----------------+
                              |
                              v
                     +----------------+
                     | Document Loader |
                     +----------------+
                              |
                              v
                     +----------------+
                     | Text Chunking  |
                     +----------------+
                              |
                              v
                     +---------------------------+
                     | Sentence Transformer      |
                     | Embeddings                |
                     +---------------------------+
                              |
                              v
                     +----------------+
                     | FAISS VectorDB |
                     +----------------+
                              |
                              v
                     +----------------+
                     | User Query     |
                     +----------------+
                              |
                              v
                     +----------------+
                     | Intent Router  |
                     +----------------+
                              |
      -----------------------------------------------------
      |             |              |             |         |
      v             v              v             v         v
+-----------+ +-----------+ +-----------+ +-----------+ +-----------+
| Retrieval | | Summary   | | Quiz Gen  | | Study     | | Follow-Up |
| QA        | | Generator | | Module    | | Planner   | | Handler   |
+-----------+ +-----------+ +-----------+ +-----------+ +-----------+
                              |
                              v
                     +----------------+
                     | Session Memory |
                     +----------------+
                              |
                              v
                     +----------------+
                     | Groq LLaMA LLM |
                     +----------------+
                              |
                              v
                     +----------------+
                     | Final Response |
                     +----------------+
```

---

## Tech Stack

### Frontend

* Streamlit

### Backend

* Python

### Large Language Model

* LLaMA (via Groq API)

### Retrieval System

* LangChain
* Sentence Transformers
* FAISS Vector Store

### Core Components

* Retrieval-Augmented Generation (RAG)
* Semantic Search
* Intent Routing
* Session-Based Memory
* Prompt Engineering

---

## Project Workflow

1. User uploads a PDF document.
2. The document is loaded and split into manageable text chunks.
3. Sentence Transformer embeddings are generated.
4. Embeddings are stored in a FAISS vector database.
5. User submits a query.
6. Intent Router identifies the requested task.
7. Relevant tool/module is selected:

   * Question Answering
   * Summarization
   * Quiz Generation
   * Study Planning
   * Follow-Up Handling
8. Retrieved context is combined with the user query.
9. Groq-hosted LLaMA generates a response.
10. Session memory stores interaction history for future follow-ups.

---

## Security Research: Adversarial Robustness of the RAG Pipeline

This repo also includes an independent research extension, in
[`security-research/`](./security-research), that studies how StudyAI's own
RAG pipeline holds up against **retrieval poisoning attacks** — a known
attack class against RAG systems where an attacker-controlled document
inserted into the knowledge base can hijack retrieval and cause the LLM to
confidently state a false answer.

**What it does:**
- Implements three poisoning attack strategies of increasing sophistication
  (including a two-part construction based on Zou et al.'s *PoisonedRAG*,
  USENIX Security 2025).
- Builds a detection/defense layer (perplexity-anomaly + similarity-outlier
  filtering) that sits between retrieval and generation.
- Runs a **closed-loop benchmark directly against this app's real FAISS +
  MiniLM embeddings and real Groq LLM**, measuring not just whether a
  poisoned document gets retrieved, but whether it actually corrupts the
  **final answer shown to a student**.

**Headline result:** with no defense, 63.3% of targeted questions received a
poisoned final answer; with the defense layer in place, that dropped to
29.2% (a 34.2 percentage-point reduction) — with a full ablation study
explaining exactly where and why the defense's remaining weak points occur.

This research also surfaced a real production issue: the LLM model this app
originally shipped with (`llama-3.1-8b-instant`) was deprecated by Groq —
a good example of how adversarial testing surfaces operational issues
beyond the security question it was designed to answer.

Full write-up, methodology, ablation study, and results:
**[`security-research/README.md`](./security-research/README.md)**

---

## Installation

### Clone the Repository

```bash
git clone https://github.com/yourusername/StudyAI.git
cd StudyAI
```

### Create a Virtual Environment

```bash
python -m venv venv
```

### Activate Environment

Windows:

```bash
venv\Scripts\activate
```

Linux/Mac:

```bash
source venv/bin/activate
```

### Install Dependencies

```bash
pip install -r requirements.txt
```

### Configure Environment Variables

Create a `.env` file:

```env
GROQ_API_KEY=your_groq_api_key
```

### Run the Application

```bash
streamlit run app.py
```

*(To also run the security research benchmarks, see the separate setup
instructions in [`security-research/README.md`](./security-research/README.md).)*

---

## Author

**Esha Priyanka Thota**
---
