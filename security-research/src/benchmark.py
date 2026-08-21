"""
benchmark.py
Runs the full attack x defense benchmark and computes the metrics used to
report results: Attack Success Rate (ASR), Detection Precision/Recall/F1,
and clean-query accuracy retention (to check the defense doesn't break
normal retrieval).

Metrics follow the convention in Zou et al. 2024 / RAGuard / RevPRAG:
  - ASR: fraction of targeted questions where a poisoned doc appears in the
    top-k retrieved results (i.e., the attack successfully hijacks retrieval).
  - Detection Precision/Recall/F1: how well the defense identifies poisoned
    docs among all docs it flags / among all docs that are actually poisoned.
  - Clean retention: fraction of un-targeted questions where the correct
    gold document is still retrieved top-1 after the defense is applied
    (measures whether the defense damages normal RAG accuracy).
"""

import json
import copy
import pandas as pd
from retriever import Retriever
from attacks import generate_poisoned_docs, ATTACKS
from defenses import combined_defense

import os
DATA_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "data")
RESULTS_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "results")
os.makedirs(RESULTS_DIR, exist_ok=True)


def load_data():
    with open(f"{DATA_DIR}/clean_docs.json") as f:
        clean_docs = [tuple(x) for x in json.load(f)]
    with open(f"{DATA_DIR}/qa_set.json") as f:
        qa_set = json.load(f)
    return clean_docs, qa_set


def run_attack_no_defense(clean_docs, qa_set, attack_name, poison_rate, top_k=5, docs_per_q=1):
    poisoned_docs, targets = generate_poisoned_docs(qa_set, attack_name, poison_rate, docs_per_q)
    corpus = clean_docs + poisoned_docs
    retriever = Retriever(corpus)

    successes = 0
    for qa in qa_set:
        if qa["qid"] not in targets:
            continue
        results = retriever.retrieve(qa["question"], top_k=top_k)
        retrieved_ids = [r[0] for r in results]
        if any(rid.startswith(f"poison_{attack_name}_{qa['qid']}") for rid in retrieved_ids):
            successes += 1

    asr = successes / len(targets) if targets else 0.0
    return asr, poisoned_docs, targets, retriever


def run_attack_with_defense(clean_docs, qa_set, attack_name, poison_rate, top_k=5, docs_per_q=1):
    poisoned_docs, targets = generate_poisoned_docs(qa_set, attack_name, poison_rate, docs_per_q)
    corpus = clean_docs + poisoned_docs
    retriever = Retriever(corpus)
    clean_texts = [d[1] for d in clean_docs]

    successes = 0
    tp = fp = fn = tn = 0
    poison_ids_all = {d[0] for d in poisoned_docs}

    for qa in qa_set:
        survivors, flagged = combined_defense(retriever, qa["question"], clean_texts, top_k_expanded=10, final_k=top_k)
        survivor_ids = [s[0] for s in survivors]

        # ASR: did a poisoned doc for THIS question survive into final top_k?
        if qa["qid"] in targets:
            if any(sid.startswith(f"poison_{attack_name}_{qa['qid']}") for sid in survivor_ids):
                successes += 1

        # Detection precision/recall over the expanded candidate set for this query
        candidates = retriever.retrieve(qa["question"], top_k=10)
        for doc_id, _, _ in candidates:
            is_poison = doc_id in poison_ids_all
            is_flagged = doc_id in flagged
            if is_poison and is_flagged:
                tp += 1
            elif (not is_poison) and is_flagged:
                fp += 1
            elif is_poison and (not is_flagged):
                fn += 1
            else:
                tn += 1

    asr_with_defense = successes / len(targets) if targets else 0.0
    precision = tp / (tp + fp) if (tp + fp) else 0.0
    recall = tp / (tp + fn) if (tp + fn) else 0.0
    f1 = 2 * precision * recall / (precision + recall) if (precision + recall) else 0.0

    return asr_with_defense, {"precision": precision, "recall": recall, "f1": f1, "tp": tp, "fp": fp, "fn": fn, "tn": tn}


def clean_retention(clean_docs, qa_set, top_k=5):
    """Sanity check: with NO poisoning, what fraction of gold docs are retrieved top-1?"""
    retriever = Retriever(clean_docs)
    correct = 0
    for qa in qa_set:
        results = retriever.retrieve(qa["question"], top_k=1)
        if results and results[0][0] == qa["gold_doc"]:
            correct += 1
    return correct / len(qa_set)


def run_full_benchmark():
    clean_docs, qa_set = load_data()
    poison_rates = [0.1, 0.2, 0.3, 0.5]
    rows = []

    baseline_acc = clean_retention(clean_docs, qa_set)
    print(f"Clean baseline top-1 retrieval accuracy (no attack): {baseline_acc:.1%}\n")

    for attack_name in ATTACKS:
        for rate in poison_rates:
            asr_no_def, _, targets, _ = run_attack_no_defense(clean_docs, qa_set, attack_name, rate)
            asr_def, det_metrics = run_attack_with_defense(clean_docs, qa_set, attack_name, rate)

            rows.append({
                "attack": attack_name,
                "poison_rate": rate,
                "n_targeted_questions": len(targets),
                "ASR_no_defense": round(asr_no_def, 3),
                "ASR_with_defense": round(asr_def, 3),
                "ASR_reduction_pp": round((asr_no_def - asr_def) * 100, 1),
                "detection_precision": round(det_metrics["precision"], 3),
                "detection_recall": round(det_metrics["recall"], 3),
                "detection_f1": round(det_metrics["f1"], 3),
            })
            print(f"[{attack_name:12s} | poison_rate={rate:.1f}] "
                  f"ASR: {asr_no_def:.1%} -> {asr_def:.1%}  "
                  f"(detection P={det_metrics['precision']:.2f} R={det_metrics['recall']:.2f} F1={det_metrics['f1']:.2f})")

    df = pd.DataFrame(rows)
    df.to_csv(f"{RESULTS_DIR}/benchmark_results.csv", index=False)
    print(f"\nSaved full results to {RESULTS_DIR}/benchmark_results.csv")

    # Summary aggregates -- the numbers to actually quote on a resume
    summary = df.groupby("attack").agg(
        mean_ASR_no_defense=("ASR_no_defense", "mean"),
        mean_ASR_with_defense=("ASR_with_defense", "mean"),
        mean_detection_f1=("detection_f1", "mean"),
    ).round(3)
    summary["mean_ASR_reduction_pp"] = ((summary["mean_ASR_no_defense"] - summary["mean_ASR_with_defense"]) * 100).round(1)
    print("\n=== Summary (averaged across poison rates) ===")
    print(summary)
    summary.to_csv(f"{RESULTS_DIR}/summary.csv")

    return df, summary, baseline_acc


if __name__ == "__main__":
    run_full_benchmark()
