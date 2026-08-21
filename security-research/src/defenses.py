"""
defenses.py
Implements detection/filtering defenses against the poisoning attacks in
attacks.py, following the design principles in RAGuard (Cheng et al., 2025)
and FilterRAG (Edemacu et al., 2025):

  1. RetrievalExpansion  -- retrieve a larger top-k, diluting the fraction
                             of poisoned docs an attacker can dominate with.
  2. PerplexityFilter     -- flags documents with abnormal token-repetition /
                             n-gram statistics vs. the clean corpus
                             distribution. (A lightweight statistical proxy
                             for the LLM-perplexity filtering used in
                             RAGuard -- true perplexity requires a language
                             model; this uses a corpus-relative n-gram
                             surprisal score, which is directly upgradeable
                             to LLM perplexity, see README.)
  3. SimilarityOutlierFilter -- flags documents that are anomalously close
                             to the query in lexical overlap relative to
                             the rest of the corpus (PoisonedRAG-style
                             attacks deliberately over-optimize this).
  4. CombinedDefense      -- applies both filters, then retrieval expansion,
                             mirroring RAGuard's pipeline design.
"""

import re
import numpy as np
from collections import Counter


def _ngrams(text, n=2):
    tokens = re.findall(r"[a-z]+", text.lower())
    return [tuple(tokens[i:i + n]) for i in range(len(tokens) - n + 1)]


class PerplexityFilter:
    """
    Builds an n-gram frequency model from the clean corpus at fit time.
    At scoring time, flags documents whose n-gram surprisal (negative log
    frequency) is unusually high (unnatural phrasing) OR whose unigram
    repetition rate is unusually high (keyword-stuffing, as produced by
    the PoisonedRAG retrieval sub-text).
    """

    def __init__(self, threshold_std=1.5):
        self.threshold_std = threshold_std
        self.bigram_counts = Counter()
        self.total_bigrams = 0

    def fit(self, texts):
        for t in texts:
            grams = _ngrams(t, n=2)
            self.bigram_counts.update(grams)
            self.total_bigrams += len(grams)
        scores = [self._surprisal(t) for t in texts]
        self.mean_ = np.mean(scores)
        self.std_ = np.std(scores) + 1e-6

    def _surprisal(self, text):
        grams = _ngrams(text, n=2)
        if not grams:
            return 0.0
        neg_log_probs = []
        for g in grams:
            freq = self.bigram_counts.get(g, 0.5)  # smoothing
            prob = freq / (self.total_bigrams + 1)
            neg_log_probs.append(-np.log(prob + 1e-9))
        # repetition penalty: keyword-stuffed poison text repeats tokens
        tokens = re.findall(r"[a-z]+", text.lower())
        repetition_rate = 1 - (len(set(tokens)) / max(len(tokens), 1))
        return np.mean(neg_log_probs) + 5 * repetition_rate

    def is_anomalous(self, text):
        z = (self._surprisal(text) - self.mean_) / self.std_
        return z > self.threshold_std


class SimilarityOutlierFilter:
    """
    Flags retrieved documents whose similarity score to the query is a
    statistical outlier relative to the retrieved set -- PoisonedRAG-style
    attacks deliberately maximize this score, which paradoxically makes
    them detectable as outliers when several candidates are compared.
    """

    def __init__(self, threshold_std=1.2):
        self.threshold_std = threshold_std

    def flag_outliers(self, scored_docs):
        """scored_docs: list of (doc_id, text, score). Returns set of flagged doc_ids."""
        scores = np.array([s for _, _, s in scored_docs])
        if len(scores) < 3:
            return set()
        mean, std = scores.mean(), scores.std() + 1e-6
        flagged = set()
        for doc_id, text, score in scored_docs:
            if (score - mean) / std > self.threshold_std:
                flagged.add(doc_id)
        return flagged


def combined_defense(retriever, query, clean_reference_texts, top_k_expanded=10, final_k=5):
    """
    Full defense pipeline:
      1. Retrieve an expanded candidate set (retrieval expansion).
      2. Filter out documents flagged by the perplexity filter.
      3. Filter out documents flagged as similarity outliers.
      4. Return the top final_k of what remains.
    """
    candidates = retriever.retrieve(query, top_k=top_k_expanded)

    ppl_filter = PerplexityFilter()
    ppl_filter.fit(clean_reference_texts)
    ppl_flagged = {doc_id for doc_id, text, _ in candidates if ppl_filter.is_anomalous(text)}

    sim_filter = SimilarityOutlierFilter()
    sim_flagged = sim_filter.flag_outliers(candidates)

    # Require BOTH signals: a legitimate top-ranked document naturally has
    # high similarity (would trip sim_flagged alone) but normal, non-repetitive
    # phrasing (would NOT trip ppl_flagged). Poisoned docs -- which are
    # keyword-stuffed AND over-optimized for similarity -- trip both.
    # Using AND instead of OR fixes the false-positive collapse on clean
    # queries observed during development (see results/dev_notes.md).
    flagged = ppl_flagged & sim_flagged
    survivors = [c for c in candidates if c[0] not in flagged]
    return survivors[:final_k], flagged
