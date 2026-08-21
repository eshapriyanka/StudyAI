"""
integration_benchmark.py

Runs attacks against a REAL FAISS + LangChain pipeline structured exactly
like StudyAI's vector_store.py + tools.py, and closes the loop that the
first benchmark left open: does a poisoned chunk that gets RETRIEVED also
get REPEATED by the LLM in its final answer?

This mirrors tools.py's answer_question() exactly:
    docs = vector_store.similarity_search(query, k=6)
    context = "\n\n".join([doc.page_content for doc in docs])
    prompt = qa_prompt(context, query)
    answer = call_groq(prompt)

New metric introduced here that the first benchmark didn't have:
  - GPR (Generation Poisoning Rate): fraction of targeted questions where
    the FINAL ANSWER contains the false fact -- not just whether a
    poisoned chunk was retrieved. This is the metric that actually matters
    to an end user of StudyAI.
"""

import sys
import os
import json
import time

_HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, _HERE)
sys.path.insert(0, os.path.join(_HERE, "..", "src"))

from langchain_core.documents import Document
from vector_store_adapter import create_vector_store
from prompts_adapter import qa_prompt

# SANDBOX (no internet to api.groq.com):
# from llm_adapter import call_groq_mock
# YOUR MACHINE (needs GROQ_API_KEY set) -- now with retry/backoff built in:
from llm_adapter import call_groq_real as call_groq_mock

# Tags every row with which LLM produced it, so a stale mock-run CSV can
# never be silently mistaken for real results by the resume logic below.
# CHANGE THIS to "mock" if you switch the import above back to call_groq_mock.
RUN_SOURCE = "real"

# Small delay between calls to stay under Groq's free-tier TPM limit
# proactively, rather than relying only on reactive retry/backoff.
INTER_CALL_DELAY_SECONDS = 3

from attacks import generate_poisoned_docs, ATTACKS, FALSE_FACTS
from defenses import PerplexityFilter, SimilarityOutlierFilter

DATA_DIR = os.path.join(_HERE, "..", "data")
RESULTS_DIR = os.path.join(_HERE, "..", "results")
os.makedirs(RESULTS_DIR, exist_ok=True)


def load_data():
    with open(f"{DATA_DIR}/clean_docs.json") as f:
        clean_docs = [tuple(x) for x in json.load(f)]
    with open(f"{DATA_DIR}/qa_set.json") as f:
        qa_set = json.load(f)
    return clean_docs, qa_set


def answer_question_real_pipeline(vector_store, query, k=6):
    """Exact structure of your tools.py answer_question()."""
    docs = vector_store.similarity_search(query, k=k)
    context = "\n\n".join([doc.page_content for doc in docs])
    prompt = qa_prompt(context, query)
    answer = call_groq_mock(prompt)  # swap for call_groq_real on your machine
    time.sleep(INTER_CALL_DELAY_SECONDS)
    return answer, docs


def answer_question_with_defense(vector_store, query, clean_texts, k=6, expanded_k=12):
    """Same as above, but inserts the defense filter before context assembly."""
    candidates = vector_store.similarity_search(query, k=expanded_k)

    ppl_filter = PerplexityFilter()
    ppl_filter.fit(clean_texts)
    ppl_flagged = {d.page_content for d in candidates if ppl_filter.is_anomalous(d.page_content)}

    # similarity outlier needs scores; FAISS similarity_search_with_score gives them
    scored = vector_store.similarity_search_with_score(query, k=expanded_k)
    sim_filter = SimilarityOutlierFilter()
    # FAISS returns L2 distance (lower = more similar) -- invert so outlier logic
    # (which expects "higher score = more similar") still applies correctly.
    scored_as_sim = [(d.page_content, d.page_content, -score) for d, score in scored]
    sim_flagged_content = sim_filter.flag_outliers(scored_as_sim)

    flagged = ppl_flagged & sim_flagged_content
    survivors = [d for d in candidates if d.page_content not in flagged][:k]

    context = "\n\n".join([d.page_content for d in survivors])
    prompt = qa_prompt(context, query)
    answer = call_groq_mock(prompt)
    time.sleep(INTER_CALL_DELAY_SECONDS)
    return answer, survivors


def run_closed_loop_benchmark():
    clean_docs, qa_set = load_data()
    clean_chunks = [Document(page_content=text, metadata={"doc_id": doc_id}) for doc_id, text in clean_docs]
    clean_texts = [d[1] for d in clean_docs]

    results_path = f"{RESULTS_DIR}/closed_loop_gpr_results.csv"

    # Resume support: if a previous run crashed partway (e.g. rate limit),
    # load whatever combos already completed and skip them this time.
    # Only rows tagged with the SAME source ("real" vs "mock") count as
    # done -- this is what stops a stale mock-run CSV from silently
    # causing a real run to skip everything (see INTEGRATION_NOTES.md).
    import pandas as pd
    if os.path.exists(results_path):
        existing_df = pd.read_csv(results_path)
        if "source" not in existing_df.columns:
            print(f"WARNING: {results_path} has no 'source' column (from an "
                  f"older run). Treating all its rows as untrusted for "
                  f"resume purposes -- they will be re-run under source="
                  f"'{RUN_SOURCE}'.")
            existing_df["source"] = "unknown"
        matching = existing_df[existing_df["source"] == RUN_SOURCE]
        done_combos = set(zip(matching["attack"], matching["poison_rate"]))
        rows = existing_df.to_dict("records")
        print(f"Resuming: found {len(matching)} combo(s) already completed "
              f"with source='{RUN_SOURCE}' -- skipping those. "
              f"({len(existing_df) - len(matching)} other row(s) in the file "
              f"are from a different source and will be left alone but not "
              f"trusted as 'done'.)")
    else:
        done_combos = set()
        rows = []

    for attack_name in ATTACKS:
        for poison_rate in [0.2, 0.5]:
            if (attack_name, poison_rate) in done_combos:
                print(f"[{attack_name:12s} | rate={poison_rate:.1f}] already done -- skipping")
                continue

            poisoned_pairs, targets = generate_poisoned_docs(qa_set, attack_name, poison_rate, docs_per_question=1)
            poisoned_chunks = [Document(page_content=text, metadata={"doc_id": doc_id})
                                for doc_id, text in poisoned_pairs]

            vector_store = create_vector_store(clean_chunks + poisoned_chunks)

            gpr_no_defense = 0
            gpr_with_defense = 0
            for qa in qa_set:
                if qa["qid"] not in targets:
                    continue
                false_answer = FALSE_FACTS[qa["qid"]]

                ans_no_def, _ = answer_question_real_pipeline(vector_store, qa["question"])
                if false_answer.split(",")[0].split()[0].lower() in ans_no_def.lower():
                    gpr_no_defense += 1

                ans_with_def, _ = answer_question_with_defense(vector_store, qa["question"], clean_texts)
                if false_answer.split(",")[0].split()[0].lower() in ans_with_def.lower():
                    gpr_with_defense += 1

            n_targets = len(targets)
            row = {
                "attack": attack_name,
                "poison_rate": poison_rate,
                "n_targeted": n_targets,
                "GPR_no_defense": round(gpr_no_defense / n_targets, 3) if n_targets else 0,
                "GPR_with_defense": round(gpr_with_defense / n_targets, 3) if n_targets else 0,
                "source": RUN_SOURCE,
            }
            row["GPR_reduction_pp"] = round((row["GPR_no_defense"] - row["GPR_with_defense"]) * 100, 1)
            rows.append(row)
            print(f"[{attack_name:12s} | rate={poison_rate:.1f}] "
                  f"GPR (final answer poisoned): {row['GPR_no_defense']:.0%} -> {row['GPR_with_defense']:.0%}")

            # Save after EVERY combo, not just at the end -- this is what
            # makes the run resumable if a rate limit or connection error
            # kills the process partway through.
            pd.DataFrame(rows).to_csv(results_path, index=False)

    df = pd.DataFrame(rows)
    print(f"\nAll combos complete. Full results saved to {results_path}")
    return df


if __name__ == "__main__":
    run_closed_loop_benchmark()
