# References

Core attack:
- Zou, W. et al. "PoisonedRAG: Knowledge Corruption Attacks to Retrieval-Augmented
  Generation of Large Language Models." USENIX Security 2025.

Defenses this benchmark's design draws on:
- Cheng, Z. et al. "Secure Retrieval-Augmented Generation against Poisoning
  Attacks" (RAGuard). arXiv:2510.25025, 2025. — retrieval expansion +
  perplexity filtering + similarity filtering.
- Edemacu, K. et al. "Defending Against Knowledge Poisoning Attacks During
  Retrieval-Augmented Generation" (FilterRAG / ML-FilterRAG). arXiv:2508.02835, 2025.
- Tan, X. et al. "RevPRAG: Revealing Poisoning Attacks in Retrieval-Augmented
  Generation through LLM Activation Analysis." ACL Findings EMNLP 2025. —
  98% TPR / ~1% FPR via LLM activation patterns; the benchmark for an
  LLM-in-the-loop extension of this project.
- Zhang, B. et al. "Traceback of Poisoning Attacks to Retrieval-Augmented
  Generation" (RAGForensics). ACM Web Conference (WWW) 2025.

Benchmarking / survey:
- Zhang, B. et al. "Benchmarking Poisoning Attacks against Retrieval-Augmented
  Generation." arXiv:2505.18543, 2025.
- "Securing Retrieval-Augmented Generation: A Taxonomy of Attacks, Defenses,
  and Future Directions." arXiv:2604.08304, 2026.
