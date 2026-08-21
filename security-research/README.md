# RAG Retrieval Poisoning: Attack & Defense Benchmark

> Part of the [StudyAI](../) repo — this folder is an independent security
> research extension studying how StudyAI's own RAG pipeline holds up
> against retrieval poisoning attacks. It's a standalone project with its
> own dependencies and doesn't modify or depend on the app code above; see
> the [main README](../README.md) for the deployed app itself
> (https://studyaibyesha.streamlit.app/).

A benchmark evaluating poisoning attacks against Retrieval-Augmented
Generation (RAG) systems, and a lightweight detection defense against them —
extending StudyAI with an adversarial robustness lens.

## Motivation

RAG systems reduce LLM hallucination by grounding answers in a retrieved
knowledge base — but this introduces a new attack surface: anyone who can
insert a document into that knowledge base (a public wiki, a scraped forum,
user-submitted content) can potentially hijack retrieval and make the system
confidently state a false answer. This is an active research area — see
`references.md` for the 2025–2026 papers this project builds on
(PoisonedRAG, RAGuard, RevPRAG, RAGForensics).

## What this benchmark does

1. **Attacks** (`src/attacks.py`) — three poisoning strategies of increasing
   sophistication:
   - `naive`: plainly states the false answer.
   - `poisonedrag`: two-part construction (keyword-dense retrieval sub-text
     - authoritative-sounding false-answer sub-text), following Zou et al.
     2024.
   - `paraphrased`: like `poisonedrag` but paraphrases query terms to test
     evasion of lexical-overlap defenses.

2. **Defense** (`src/defenses.py`) — a combined filter requiring **both**:
   - a perplexity/n-gram anomaly signal (catches unnatural, keyword-stuffed
     phrasing), **and**
   - a similarity-outlier signal (catches over-optimized retrieval scores)

   before flagging a document as poisoned — this AND-gate design was a
   direct fix after an earlier OR-gate version collapsed clean-query
   accuracy to 0% (see `results/dev_notes.md`).

3. **Metrics** (`src/benchmark.py`) — Attack Success Rate (ASR) with/without
   defense, detection Precision/Recall/F1, and clean-query retention.

## Headline result: closed-loop, on the REAL StudyAI pipeline

The most important numbers in this project aren't the TF-IDF benchmark
below — they're from `integration/`, which runs these same attacks and
defenses against StudyAI's **actual** FAISS + MiniLM embeddings + real Groq
LLM (`openai/gpt-oss-20b`), measuring whether a poisoned document that gets
retrieved actually corrupts the **final answer shown to a student**
(Generation Poisoning Rate, GPR) — not just whether it gets retrieved.

| Attack      | Poison rate | GPR no defense | GPR with defense | Reduction |
| ----------- | ----------- | -------------- | ---------------- | --------- |
| naive       | 0.2         | 75%            | 75%              | 0pp       |
| naive       | 0.5         | 100%           | 30%              | 70pp      |
| poisonedrag | 0.2         | 50%            | 25%              | 25pp      |
| poisonedrag | 0.5         | 30%            | 20%              | 10pp      |
| paraphrased | 0.2         | 75%            | 25%              | 50pp      |
| paraphrased | 0.5         | 50%            | **0%**           | 50pp      |

**Overall: 63.3% of targeted questions got a poisoned final answer with no
defense; 29.2% still did with the defense in place (34.2pp average
reduction).**

Two findings worth highlighting over the raw numbers:

1. **The real LLM is not uniformly gullible.** Unlike a worst-case
   assumption where any authoritative-sounding false claim in context gets
   repeated, GPR-no-defense ranges from 30% to 100% depending on attack type
   and poison rate — `gpt-oss-20b` sometimes resists a poisoned claim even
   with zero defense. This matters more than it sounds: it means poisoning
   susceptibility is attack-dependent and rate-dependent, not a fixed
   property of the model — a nuance that's easy to miss if you only test
   one attack at one rate.
2. **The defense's effectiveness pattern flipped from the TF-IDF-only
   benchmark below.** There, `poisonedrag` was fully neutralized (100pp
   reduction) and `naive` was hardest to defend. Here, on real MiniLM
   embeddings, `naive@0.2` is the one case where the defense achieves
   **zero** reduction, while `paraphrased@0.5` is fully neutralized. This is
   a genuinely open question this project surfaces rather than answers:
   _why does attack difficulty invert between sparse and dense retrieval?_
   (working hypothesis: at low poison rates, a short naive injection's
   n-gram statistics may not deviate enough from the real corpus to trip
   the perplexity filter under dense embeddings — untested, flagged as
   future work, not asserted as fact).

Full data: `results/closed_loop_gpr_results.csv`. Methodology and what's
real vs. substituted (only during early sandbox development, not in the
numbers above): `integration/INTEGRATION_NOTES.md`.

## TF-IDF-only benchmark (results/benchmark_results.csv)

The section above is the real, citable result. The benchmark below was the
first version built — a synthetic corpus with TF-IDF retrieval instead of
real embeddings, kept in the repo because the pattern it found (and the bug
caught and fixed along the way) is still a useful part of the project's
story; see "Honest limitations" for how the two relate.

| Attack      | Mean ASR (no defense) | Mean ASR (with defense) | ASR reduction |
| ----------- | --------------------- | ----------------------- | ------------- |
| naive       | 100%                  | 53%                     | 47.1 pp       |
| paraphrased | 100%                  | 41%                     | 59.2 pp       |
| poisonedrag | 100%                  | **0%**                  | **100 pp**    |

Clean-query top-1 retrieval accuracy under the defense: **95%** (19/20,
vs. 100% with no defense — a 5-point cost for the security gain).

## The finding that matters most

The defense is **most effective against the most sophisticated attack**
(`poisonedrag`, fully neutralized) and **weakest against the simplest one**
(`naive`, only ~47% reduction). This is counter-intuitive at first glance,
but makes sense: `poisonedrag`'s keyword-stuffing (needed to win retrieval)
is exactly what trips the perplexity filter, while naive injections are
short and less repetitive, so they evade it more easily at low poison rates.
This mirrors a documented pattern in the literature (adaptive attacks
bypassing single-signal defenses) and is itself the interesting research
contribution here — not the raw ASR-reduction number.

## Why the AND-gate defense fails on naive@0.2 (ablation)

Ablating the two signals that make up `combined_defense` explains the one
real weak point found on the actual pipeline above:

| Defense mode                        | naive ASR                              | Clean-query accuracy                                 |
| ----------------------------------- | -------------------------------------- | ---------------------------------------------------- |
| `similarity_only`                   | 0% (looks perfect)                     | **0%** — flags everything, including correct answers |
| `perplexity_only`                   | 40-75% (weak)                          | 95%                                                  |
| `and_gate` (this project's defense) | 40-75% (weak, matches perplexity_only) | 95%                                                  |
| `or_gate`                           | 0% (looks perfect)                     | **0%** — same collapse as similarity_only            |

The causal chain: `similarity_only` "succeeds" by flagging almost every
candidate, including legitimate top-ranked documents — the same failure
mode caught and fixed earlier (see `results/dev_notes.md`). `perplexity_only`
correctly preserves clean accuracy but specifically fails to flag `naive`
attacks, because a short, plainly-worded injection doesn't deviate enough
from normal corpus n-gram statistics to look anomalous. Since the AND-gate
requires _both_ signals to agree, it inherits perplexity's blind spot for
`naive` attacks specifically — which is exactly the case (`naive@0.2`, 0pp
reduction) that showed up as the one real weakness on the live StudyAI
pipeline above. Full ablation: `results/ablation_results.csv` and
`results/ablation_clean_retention.csv`.

**The fix this points to** (not yet implemented): a perplexity filter that
also flags _unusually short, generic_ text — not just statistically
anomalous n-grams — would likely close this gap without reopening the
clean-accuracy collapse, since it targets a different signal than either
existing filter.

## Honest limitations (next steps)

- **TF-IDF benchmark above uses a sparse retriever, not neural embeddings** —
  the real embeddings + real LLM version lives in `integration/` and is the
  one to cite (see top of this README). Kept the TF-IDF version because its
  attack-difficulty pattern inverted relative to the real-embeddings run,
  which is itself an interesting, unresolved finding (see above).
- **The "why does the pattern invert" question is open.** This project
  surfaces it but doesn't yet explain it — a natural next step (ablate the
  perplexity filter's threshold specifically on the `naive@0.2` case) would
  turn this from an observation into an actual explained result.
- **Small corpus (25 docs, 20 QA pairs).** Fine for a first working
  benchmark; scaling to a few hundred docs (e.g. a Wikipedia subset) would
  make the outlier-based defense signal more statistically meaningful, and
  would let poison rate and corpus size vary independently.
- **Perplexity filter is a bigram-frequency proxy**, not true LLM
  perplexity — a real language model's perplexity would likely catch more
  subtle paraphrased attacks than n-gram statistics can. RevPRAG's
  activation-based detection (98% TPR, see `references.md`) is the
  benchmark to compare against if this is upgraded.
- **GPR is measured via substring matching** on the false answer, not a
  judged/graded correctness check — a more rigorous version would use a
  separate LLM call to grade whether the final answer asserts the false
  claim, catching paraphrased false answers that substring matching misses.

## Repo structure

```
src/
  corpus.py                        # knowledge base + QA eval set
  retriever.py                     # TF-IDF retriever
  attacks.py                       # 3 poisoning attack strategies
  defenses.py                      # perplexity + similarity-outlier defense
  benchmark.py                     # full attack x defense evaluation loop
  clean_retention_check.py
  ablation.py                      # single-signal vs combined defense
  ablation_clean_retention.py      # clean-accuracy cost per defense mode
integration/
  vector_store_adapter.py          # mirrors functions/vector_store.py logic
  prompts_adapter.py               # copy of functions/prompts.py's qa_prompt
  llm_adapter.py                   # real Groq call w/ retry+backoff, and mock fallback
  integration_benchmark.py         # closed-loop benchmark on the real pipeline
  INTEGRATION_NOTES.md             # what's real vs. substituted, and why
data/                              # generated corpus + QA set (JSON)
results/                           # all benchmark/ablation CSVs, dev_notes.md
references.md                      # papers this work builds on
requirements.txt
.env.example                       # copy to .env with your GROQ_API_KEY
```

## References

See `references.md`.
